"""Data/model preflight, official OpenPI training, and held-out action evaluation."""
from pathlib import Path
import argparse
import dataclasses
import json
import os
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ['HF_LEROBOT_HOME'] = str(ROOT / 'lerobot_home')
from openpi_dh_config import CFG, TRAIN_ID, make_config, register
from thor_compat import apply_thor_compat

def report(name, value):
    (ROOT / 'reports').mkdir(exist_ok=True)
    p = ROOT / 'reports' / (name + '.json')
    p.write_text(json.dumps(value, indent=2, default=lambda v: str(v) if isinstance(v, Path) else v.tolist()))
    print(name.upper(), json.dumps(value, default=str), flush=True)

def normalize():
    import h5py
    from openpi.shared import normalize as norm
    source = Path(CFG['source_dataset'])
    manifest = json.loads((source / 'dataset.json').read_text())
    split = set(json.loads((source / 'splits.json').read_text())['train'])
    state_stats, action_stats = norm.RunningStats(), norm.RunningStats()
    count = 0
    for ep in manifest['episodes']:
        if ep['source_episode'] not in split:
            continue
        with h5py.File(ep['hdf5'], 'r') as f:
            state = np.asarray(f['observations/qpos'], dtype=np.float32)
            actions = np.asarray(f['action'], dtype=np.float32)
        state_stats.update(state)
        indices = np.minimum(np.arange(len(actions))[:, None] + np.arange(CFG['action_horizon']), len(actions) - 1)
        action_stats.update(actions[indices].reshape(-1, 7))
        count += len(actions)
    config = make_config()
    path = config.assets_dirs / TRAIN_ID
    norm.save(path, {'state': state_stats.get_statistics(), 'actions': action_stats.get_statistics()})
    report('normalization', {'train_rows': count, 'train_episodes': len(split), 'source_split': 'train',
                             'action_window': CFG['action_horizon'], 'norm_path': str(path)})

def data_smoke():
    import jax
    from openpi.training import data_loader
    config = make_config(); register(config)
    loader = data_loader.create_data_loader(config, shuffle=False, num_batches=1)
    observation, actions = next(iter(loader))
    assert observation.state.shape == (CFG['batch_size'], 32)
    assert actions.shape == (CFG['batch_size'], CFG['action_horizon'], 32)
    assert np.isfinite(np.asarray(actions)).all()
    assert set(observation.images) == {'base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'}
    assert not np.asarray(observation.image_masks['right_wrist_0_rgb']).any()
    report('data_smoke', {'status': 'passed', 'devices': [str(x) for x in jax.devices()],
        'state_shape': list(observation.state.shape), 'actions_shape': list(actions.shape),
        'images': {k: list(v.shape) for k, v in observation.images.items()}})

def steps(path):
    return sorted(int(p.name) for p in Path(path).iterdir()
                  if p.is_dir() and p.name.isdigit() and (p / 'params').is_dir()) if Path(path).exists() else []

def train(smoke=False):
    apply_thor_compat()
    from scripts import train as official_train
    config = make_config(smoke=smoke)
    checkpoint_dir = Path(config.checkpoint_dir)
    saved_steps = steps(checkpoint_dir)
    if checkpoint_dir.exists() and not saved_steps:
        # Preserve the failed initialization for inspection; it cannot be resumed.
        checkpoint_dir.rename(checkpoint_dir.with_name(checkpoint_dir.name + '.incomplete-' + str(time.time_ns())))
    config = dataclasses.replace(config, resume=bool(saved_steps))
    register(config)
    if smoke:
        previous = steps(config.checkpoint_dir)
        if previous and max(previous) >= 3:
            report('checkpoint_smoke', {'status': 'passed', 'checkpoint_steps': previous, 'reused': True})
            return
        official_train.main(config)
        first = steps(config.checkpoint_dir)
        assert first, 'No pilot checkpoint was saved'
        resumed = dataclasses.replace(config, num_train_steps=4, resume=True)
        official_train.main(resumed)
        final = steps(config.checkpoint_dir)
        assert final and max(final) > max(first), 'Checkpoint restore did not advance training'
        report('checkpoint_smoke', {'status': 'passed', 'first_steps': first, 'resumed_steps': final})
    else:
        report('training_config', {'steps': CFG['steps'], 'batch_size': CFG['batch_size'],
            'dataset': CFG['source_dataset'], 'action_horizon': CFG['action_horizon'],
            'native_action_dim': 7, 'model_action_dim': 32, 'checkpoint_dir': str(config.checkpoint_dir),
            'resume': config.resume, 'save_interval': CFG['save_interval'], 'keep_period': CFG['keep_period']})
        official_train.main(config)
        report('training_complete', {'status': 'complete', 'steps': CFG['steps'],
                                     'checkpoints': steps(config.checkpoint_dir)})

def evaluate():
    import h5py
    apply_thor_compat()
    from openpi.policies import policy_config
    config = make_config(); ckpts = steps(config.checkpoint_dir)
    if not ckpts:
        raise RuntimeError('No trained checkpoint available')
    checkpoint = Path(config.checkpoint_dir) / str(max(ckpts))
    policy = policy_config.create_trained_policy(config, checkpoint)
    source = Path(CFG['source_dataset']); manifest = json.loads((source / 'dataset.json').read_text())
    validation = set(json.loads((source / 'splits.json').read_text())['validation'])
    errors = []; rows = []
    for ep in manifest['episodes']:
        if ep['source_episode'] not in validation:
            continue
        with h5py.File(ep['hdf5'], 'r') as f:
            for index in np.linspace(0, ep['rows'] - 1, 8, dtype=int):
                observation = {'images': {c: np.asarray(f['observations/images/' + c][index]) for c in ['workspace', 'wrist']},
                    'state': np.asarray(f['observations/qpos'][index]), 'prompt': CFG['task_prompt']}
                prediction = np.asarray(policy.infer(observation)['actions'])
                assert prediction.shape == (CFG['action_horizon'], 7) and np.isfinite(prediction).all()
                target = np.asarray(f['action'][index]); error = np.abs(prediction[0] - target)
                errors.append(error); rows.append({'episode': ep['source_episode'], 'frame': int(index), 'absolute_error': error.tolist()})
    values = np.stack(errors)
    report('offline_evaluation', {'method': 'held_out_teacher_forced_first_action_error',
        'checkpoint': str(checkpoint), 'episodes': len(validation), 'observations': len(rows),
        'joint_mae_rad': values[:, :6].mean(axis=0).tolist(), 'dh_mae_normalized': float(values[:, 6].mean()), 'samples': rows})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['normalization', 'data-smoke', 'checkpoint-smoke', 'train', 'evaluate'])
    stage = parser.parse_args().stage
    {'normalization': normalize, 'data-smoke': data_smoke, 'checkpoint-smoke': lambda: train(True),
     'train': train, 'evaluate': evaluate}[stage]()
