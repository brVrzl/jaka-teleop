"""Create compact LeRobot v2 train/validation views from immutable clean58 HDF5."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import time
import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text())
_dataset = Path(os.environ.get('JAKA_DATASET_ROOT', CFG['source_dataset']))
CFG['source_dataset'] = str((_dataset if _dataset.is_absolute() else ROOT / _dataset).resolve())
SOURCE = Path(CFG['source_dataset'])
FPS = 30
CAMERAS = ('workspace', 'wrist')
NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6', 'dh_position']
ffmpeg = shutil.which('ffmpeg')
if not ffmpeg:
    raise RuntimeError('ffmpeg with libx264 is required for the derived view')
lock = (ROOT / 'export.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
manifest = json.loads((SOURCE / 'dataset.json').read_text())
split_manifest = json.loads((SOURCE / 'splits.json').read_text())
assert len(manifest['episodes']) == 58
assert len(split_manifest['train']) == 48 and len(split_manifest['validation']) == 10
assert not set(split_manifest['train']) & set(split_manifest['validation'])
lookup = {x['source_episode']: x for x in manifest['episodes']}
assert set(lookup) == set(split_manifest['train']) | set(split_manifest['validation'])

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2)); temporary.replace(path)

def video_valid(path, frames):
    if not path.is_file():
        return False
    cap = cv2.VideoCapture(str(path))
    ok = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == frames and
          abs(cap.get(cv2.CAP_PROP_FPS) - FPS) < .01 and
          int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640 and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480)
    cap.release()
    return ok

def encode(dataset, target):
    n = len(dataset)
    if video_valid(target, n):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.stem + '.partial.mp4')
    command = [ffmpeg, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '640x480', '-r', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '2',
               '-preset', 'fast', '-crf', '18', '-g', '30', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temp)]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for a in range(0, n, 16):
            pixels = np.asarray(dataset[a:a + 16])
            assert pixels.dtype == np.uint8 and pixels.shape[1:] == (480, 640, 3)
            proc.stdin.write(pixels.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg failed: ' + str(target))
    except BaseException:
        proc.kill(); proc.wait(); raise
    if not video_valid(temp, n):
        raise RuntimeError('Encoded frame count/format mismatch: ' + str(temp))
    temp.replace(target)

features = {
    'observation.state': {'dtype': 'float32', 'shape': [7], 'names': NAMES},
    'action': {'dtype': 'float32', 'shape': [7], 'names': NAMES},
    'timestamp': {'dtype': 'float32', 'shape': [1], 'names': None},
    **{x: {'dtype': 'int64', 'shape': [1], 'names': None}
       for x in ['episode_index', 'frame_index', 'index', 'task_index']},
    **{'observation.images.' + c: {'dtype': 'video', 'shape': [480, 640, 3],
        'names': ['height', 'width', 'channels'], 'video_info': {'video.fps': FPS, 'video.codec': 'h264',
        'video.pix_fmt': 'yuv420p', 'video.is_depth_map': False, 'has_audio': False}} for c in CAMERAS}
}
total = 0
for split, repo_key in [('train', 'train_repo_id'), ('validation', 'validation_repo_id')]:
    view = ROOT / 'lerobot_home' / CFG[repo_key]
    (view / 'meta').mkdir(parents=True, exist_ok=True)
    episodes = []; offset = 0
    for index, source_id in enumerate(split_manifest[split]):
        item = lookup[source_id]; n = int(item['rows'])
        done_path = view / 'meta' / ('episode_' + str(index).zfill(6) + '.ready.json')
        data_path = view / 'data/chunk-000' / f'episode_{index:06d}.parquet'
        video_paths = {c: view / f'videos/observation.images.{c}/chunk-000/episode_{index:06d}.mp4' for c in CAMERAS}
        with h5py.File(item['hdf5'], 'r') as h5:
            state = np.asarray(h5['observations/qpos'], dtype=np.float32)
            action = np.asarray(h5['action'], dtype=np.float32)
            assert state.shape == action.shape == (n, 7)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            if not done_path.exists():
                for c in CAMERAS:
                    encode(h5['observations/images/' + c], video_paths[c])
                data_path.parent.mkdir(parents=True, exist_ok=True)
                columns = {'observation.state': pa.array(state.tolist(), type=pa.list_(pa.float32(), 7)),
                           'action': pa.array(action.tolist(), type=pa.list_(pa.float32(), 7)),
                           'timestamp': pa.array(np.arange(n, dtype=np.float32) / FPS),
                           'episode_index': pa.array(np.full(n, index, dtype=np.int64)),
                           'frame_index': pa.array(np.arange(n, dtype=np.int64)),
                           'index': pa.array(np.arange(offset, offset + n, dtype=np.int64)),
                           'task_index': pa.array(np.zeros(n, dtype=np.int64))}
                temp = data_path.with_suffix('.partial.parquet'); pq.write_table(pa.table(columns), temp, compression='zstd'); temp.replace(data_path)
                write_json(done_path, {'source_episode': source_id, 'source_hdf5': item['hdf5'], 'rows': n, 'split': split})
            assert pq.read_metadata(data_path).num_rows == n
            for v in video_paths.values():
                assert video_valid(v, n)
        episodes.append({'episode_index': index, 'tasks': [CFG['task_prompt']], 'length': n,
                         'source_episode': source_id, 'source_hdf5': item['hdf5']})
        offset += n; total += n
        write_json(ROOT / 'export_status.json', {'state': 'exporting', 'split': split,
                   'completed_split_episodes': index + 1, 'split_episodes': len(split_manifest[split]), 'total_rows_processed': total})
        print('EXPORTED', split, index + 1, '/', len(split_manifest[split]), 'ROWS', n, flush=True)
    info = {'codebase_version': 'v2.0', 'robot_type': 'jaka_mini2_dh_pge', 'fps': FPS,
            'total_episodes': len(episodes), 'total_frames': offset, 'total_tasks': 1, 'total_videos': 2 * len(episodes),
            'total_chunks': 1, 'chunks_size': 1000, 'data_files_size_in_mb': 100, 'video_files_size_in_mb': 200,
            'splits': {split: f'0:{len(episodes)}'}, 'features': features,
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            'video_path': 'videos/{video_key}/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.mp4'}
    write_json(view / 'meta/info.json', info)
    (view / 'meta/episodes.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in episodes))
    (view / 'meta/tasks.jsonl').write_text(json.dumps({'task_index': 0, 'task': CFG['task_prompt']}) + '\n')
    # LeRobot metadata; policy normalization is computed by OpenPI from the training HDF5 only.
    write_json(view / 'meta/stats.json', {})
assert total == 44223
write_json(ROOT / 'DATA_READY.json', {'episodes': 58, 'train_episodes': 48, 'validation_episodes': 10,
                                      'rows': total, 'source_dataset': str(SOURCE), 'fps': FPS,
                                      'state_dim': 7, 'action_dim': 7, 'camera_order': list(CAMERAS)})
write_json(ROOT / 'export_status.json', {'state': 'complete', 'episodes': 58, 'rows': total})
print('DH7_OPENPI_DATA=PASS', flush=True)
