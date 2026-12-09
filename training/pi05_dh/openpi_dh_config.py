"""DH7 transforms and the existing OpenPI/JAX pi0.5 LoRA configuration path."""
import dataclasses
import json
import os
from pathlib import Path
from typing import Any
import numpy as np
from openpi.models import pi0_config
from openpi.training import config as registry
from openpi.training import optimizer, weight_loaders
from openpi.training.config import ModelTransformFactory
from openpi.transforms import DataTransformFn, Group, RepackTransform

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text())
_dataset = Path(os.environ.get('JAKA_DATASET_ROOT', CFG['source_dataset']))
CFG['source_dataset'] = str((_dataset if _dataset.is_absolute() else ROOT / _dataset).resolve())
TRAIN_ID = CFG['train_repo_id']

def rgb_hwc(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    image = np.asarray(value)
    if image.shape == (3, 480, 640):
        image = image.transpose(1, 2, 0)
    if image.shape != (480, 640, 3):
        raise ValueError('Expected 480x640 RGB image: ' + str(image.shape))
    if image.dtype != np.uint8:
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError('Floating RGB input must be finite and in [0,1]')
        image = np.rint(image * 255).astype(np.uint8)
    return np.ascontiguousarray(image)

@dataclasses.dataclass(frozen=True)
class DhInputs(DataTransformFn):
    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        images = data['images']
        if set(images) != {'workspace', 'wrist'}:
            raise ValueError('Expected workspace and wrist images')
        workspace, wrist = rgb_hwc(images['workspace']), rgb_hwc(images['wrist'])
        state = np.asarray(data['state'], dtype=np.float32)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError('Expected finite state7')
        prompt = data.get('prompt', CFG['task_prompt'])
        if not isinstance(prompt, str):
            prompt = np.asarray(prompt).item()
        if prompt != CFG['task_prompt']:
            raise ValueError('Task prompt mismatch')
        out = {'image': {'base_0_rgb': workspace, 'left_wrist_0_rgb': wrist,
                         'right_wrist_0_rgb': np.zeros_like(workspace)},
               'image_mask': {'base_0_rgb': np.asarray(True), 'left_wrist_0_rgb': np.asarray(True),
                              'right_wrist_0_rgb': np.asarray(False)},
               'state': state, 'prompt': np.asarray(prompt)}
        if 'actions' in data:
            actions = np.asarray(data['actions'], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != 7 or not np.isfinite(actions).all():
                raise ValueError('Expected finite [horizon,7] absolute actions')
            out['actions'] = actions
        return out

@dataclasses.dataclass(frozen=True)
class DhOutputs(DataTransformFn):
    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if 'actions' in data:
            actions = np.asarray(data['actions'])
            if actions.shape[-1] == 32:
                actions = actions[..., :7]
            if actions.shape[-1] != 7 or not np.isfinite(actions).all():
                raise ValueError('Expected finite action7 output')
            data = {**data, 'actions': actions}
        return data

@dataclasses.dataclass(frozen=True)
class DhDataConfig(registry.DataConfigFactory):
    repo_id: str = TRAIN_ID
    assets: registry.AssetsConfig = dataclasses.field(default_factory=lambda: registry.AssetsConfig(asset_id=TRAIN_ID))

    def create(self, assets_dirs: Path, model_config: pi0_config.Pi0Config):
        base = self.create_base_config(assets_dirs, model_config)
        return dataclasses.replace(base,
            repack_transforms=Group(inputs=[RepackTransform({
                'images': {'workspace': 'observation.images.workspace', 'wrist': 'observation.images.wrist'},
                'state': 'observation.state', 'actions': 'action', 'prompt': 'prompt', 'task_index': 'task_index'})]),
            data_transforms=Group(inputs=[DhInputs()], outputs=[DhOutputs()]),
            model_transforms=ModelTransformFactory(default_prompt=CFG['task_prompt'])(model_config),
            action_sequence_keys=('action',), prompt_from_task=True)

def make_config(*, smoke=False, resume=False, validation=False):
    model = pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=CFG['action_horizon'],
        paligemma_variant=CFG['paligemma_variant'], action_expert_variant=CFG['action_expert_variant'])
    return registry.TrainConfig(name='pi05_dh_clean58', project_name='jaka_dh',
        exp_name='smoke' if smoke else 'lora_20261208', model=model,
        data=DhDataConfig(repo_id=CFG['validation_repo_id'] if validation else TRAIN_ID),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(ROOT / 'weights/params')),
        assets_base_dir=str(ROOT / 'assets'), checkpoint_base_dir=str(ROOT / 'checkpoints'),
        seed=CFG['seed'], batch_size=CFG['batch_size'], num_workers=0,
        num_train_steps=2 if smoke else CFG['steps'], log_interval=1 if smoke else 10,
        save_interval=1 if smoke else CFG['save_interval'],
        keep_period=None if smoke else CFG['keep_period'], overwrite=False, resume=resume,
        wandb_enabled=False, freeze_filter=model.get_freeze_filter(), ema_decay=None,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=CFG['warmup_steps'],
            peak_lr=CFG['learning_rate'], decay_steps=CFG['steps'], decay_lr=1e-6),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        policy_metadata={'task': CFG['task_prompt'], 'action_semantics': 'absolute_native_target',
                         'state_dim': 7, 'action_dim': 7, 'camera_order': ['workspace', 'wrist']})

def register(config):
    if not any(c.name == config.name for c in registry._CONFIGS):
        registry._CONFIGS.append(config)
    registry._CONFIGS_DICT[config.name] = config
