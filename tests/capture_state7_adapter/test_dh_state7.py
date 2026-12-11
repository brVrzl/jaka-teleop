from copy import deepcopy
import pytest
from episode_dataset.dh_state import measured_state7


def sample(position=400):
    return {'timestamp_ns': 200_000_000, 'arm_measured_rad': [0., 1., 2., 3., 4., 5.],
            'dh_cache_query_valid': True, 'dh_command': {'position_permille': 1000},
            'dh_cached_feedback': {'source': 'controller_cache', 'valid': True,
                'sdk_result': 0, 'initialization': 1, 'grip': 1,
                'position_permille': position,
                'query_start_ns': 150_000_000, 'query_end_ns': 160_000_000,
                'freshness_verified': False, 'device_sample_ns': None}}


@pytest.mark.parametrize('position', [0, 400, 1000])
def test_measured_state_is_independent_of_command(position):
    s = sample(position)
    assert measured_state7(s) == [0., 1., 2., 3., 4., 5., position / 1000]


@pytest.mark.parametrize('field,value', [
    ('position_permille', -1), ('position_permille', 1001),
    ('position_permille', True), ('valid', False), ('sdk_result', 2),
    ('initialization', 0), ('grip', 4), ('source', 'commanded'),
    ('query_start_ns', 170_000_000), ('query_end_ns', 201_000_000),
    ('query_end_ns', None), ('query_start_ns', 0),
])
def test_reject_invalid_feedback(field, value):
    s = sample()
    s['dh_cached_feedback'][field] = value
    with pytest.raises(ValueError):
        measured_state7(s)


def test_reject_missing_feedback_even_with_valid_command():
    s = sample()
    del s['dh_cached_feedback']
    with pytest.raises(ValueError):
        measured_state7(s)


def test_reject_stale_query():
    s = sample()
    s['timestamp_ns'] = 300_000_001
    with pytest.raises(ValueError):
        measured_state7(s)


def test_reject_nonfinite_arm_state():
    s = sample()
    s['arm_measured_rad'][2] = float('nan')
    with pytest.raises(ValueError):
        measured_state7(s)


def test_state7_roundtrip_and_tamper_rejection(tmp_path):
    import json
    import numpy as np
    import pyarrow.parquet as pq
    from episode_dataset.raw_episode import RawEpisodeWriter
    from episode_dataset.validation import validate_episode
    from episode_dataset.exporters import export_act_hdf5
    import h5py

    writer = RawEpisodeWriter(tmp_path / 'derived', task_name='test gripper',
        operator='test', dataset_profile='jaka_dh_7d_v1',
        metadata={'dh_state_source': 'controller_cache',
                  'dh_device_freshness_verified': False})
    def records():
        for i, position in enumerate((0, 400, 1000)):
            s = sample(position)
            s['arm_measured_rad'] = [0.] * 6
            s['timestamp_ns'] += round(i * 1e9 / 30)
            cache = s['dh_cached_feedback']
            cache['query_start_ns'] += round(i * 1e9 / 30)
            cache['query_end_ns'] += round(i * 1e9 / 30)
            cache.update(freshness_verified=False, device_sample_ns=None)
            row = {'frame_index': i, 'timestamp_ns': s['timestamp_ns'],
                   'observation.state': measured_state7(s),
                   'action': [0.] * 6 + [1.]}
            image = np.zeros((48, 64, 3), dtype=np.uint8)
            yield row, image, image, {'dh_cached_feedback': cache}
    episode = writer.import_aligned_rows(records(), reviewed_success=True)
    report = validate_episode(episode, deep=True)
    assert report['valid'], report
    table = pq.read_table(episode / 'frames.parquet')
    states = np.asarray(table['observation.state'].to_pylist())
    assert states.shape == (3, 7)
    np.testing.assert_allclose(states[:, -1], [0, .4, 1])
    output = export_act_hdf5(episode, tmp_path / 'test.hdf5')
    with h5py.File(output) as f:
        assert f['observations/qpos'].shape == (3, 7)
        assert f['action'].shape == (3, 7)
        assert f['observations/images/workspace'].shape == (3, 48, 64, 3)
    audit = episode / 'audit/dh_feedback.jsonl'
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    rows[1]['position_permille'] = 900
    audit.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert not validate_episode(episode, deep=True)['valid']


def test_state7_lerobot_export_preserves_contract_and_cache_provenance(
    tmp_path, monkeypatch
):
    import json
    import sys
    import types
    import numpy as np
    from episode_dataset.exporters import export_lerobot_v3
    from episode_dataset.raw_episode import RawEpisodeWriter

    writer = RawEpisodeWriter(
        tmp_path / 'derived',
        task_name='pick',
        operator='test',
        dataset_profile='jaka_dh_7d_v1',
    )

    def records():
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        for index, position in enumerate((0, 400, 1000)):
            state_sample = sample(position)
            state_sample['arm_measured_rad'] = [0.0] * 6
            state_sample['timestamp_ns'] += round(index * 1e9 / 30)
            cache = state_sample['dh_cached_feedback']
            cache['query_start_ns'] += round(index * 1e9 / 30)
            cache['query_end_ns'] += round(index * 1e9 / 30)
            row = {
                'frame_index': index,
                'timestamp_ns': state_sample['timestamp_ns'],
                'observation.state': measured_state7(state_sample),
                'action': [0.0] * 6 + [1.0],
            }
            yield row, image, image, {'dh_cached_feedback': cache}

    episode = writer.import_aligned_rows(records(), reviewed_success=True)

    class FakeLeRobotDataset:
        created = None

        def __init__(self, root):
            self.root = root
            self.frames = []

        @classmethod
        def create(cls, **kwargs):
            root = kwargs['root']
            (root / 'meta').mkdir(parents=True)
            cls.created = cls(root)
            cls.created.create_kwargs = kwargs
            return cls.created

        def add_frame(self, frame):
            self.frames.append(frame)

        def save_episode(self):
            pass

        def finalize(self):
            pass

        def has_pending_frames(self):
            return False

    module = types.ModuleType('lerobot.datasets.lerobot_dataset')
    module.LeRobotDataset = FakeLeRobotDataset
    monkeypatch.setitem(sys.modules, 'lerobot', types.ModuleType('lerobot'))
    monkeypatch.setitem(sys.modules, 'lerobot.datasets', types.ModuleType('lerobot.datasets'))
    monkeypatch.setitem(
        sys.modules,
        'lerobot.datasets.lerobot_dataset',
        module,
    )

    output = export_lerobot_v3(episode, tmp_path / 'lerobot', repo_id='local/state7')
    fake = FakeLeRobotDataset.created
    assert fake.create_kwargs['features']['observation.state']['shape'] == (7,)
    assert fake.create_kwargs['features']['action']['shape'] == (7,)
    assert fake.frames[0]['observation.state'].shape == (7,)
    assert fake.frames[0]['action'].shape == (7,)
    provenance = json.loads(
        (output / 'meta' / 'embodied_lab_raw_provenance.json').read_text()
    )
    assert provenance['dataset_profile'] == 'jaka_dh_7d_v1'
    assert provenance['dh_measured_state_in_observation'] is True
    assert provenance['dh_state_timestamp_semantics'] == (
        'controller_query_completion_not_device_sample'
    )
    assert provenance['dh_device_freshness_verified'] is False
