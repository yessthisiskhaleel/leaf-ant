"""Independent evaluation data guards with fixtures; no downloads or model use."""
import importlib.util
import json
from pathlib import Path

import pytest

from leafant.checkpoint import fingerprint
from leafant.competition import suite_hash
from leafant.data import read_jsonl, write_jsonl


def row(state):
    return dict(state=state, questions={'q': {'type': 'choice', 'criteria': ['a', 'b']}}, expected={'q': 'a'})


def setup(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'scripts/freeze_independent_panel.py'
    spec = importlib.util.spec_from_file_location('freeze_independent_panel_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    training, development = tmp_path / 'data', tmp_path / 'development'
    training.mkdir()
    development.mkdir()
    rows = [row('seen in training')]
    write_jsonl(training / 'train.jsonl', rows)
    (training / 'data_manifest.json').write_text(json.dumps(dict(rows=1, sha256=fingerprint(rows, sort_keys=False), unavailable={})))
    old = [row('seen in development')]
    write_jsonl(development / 'fixture.jsonl', old)
    (development / 'manifest.json').write_text(json.dumps(dict(unavailable={}, suites={'fixture': dict(
        mapper='ag_news', split='test', rows=1, sha256=suite_hash(old))})))
    candidates = rows + old + [row('new one'), row('new two'), row('new one'), row('new three')]
    monkeypatch.setattr(module, 'mapped', lambda *args, **kwargs: candidates)
    return module, training / 'train.jsonl', development


def test_training_development_overlap_and_duplicate_states_are_excluded(tmp_path, monkeypatch):
    module, training, development = setup(tmp_path, monkeypatch)
    result = module.freeze(development, training, tmp_path / 'final', per_suite=10)
    states = {row['state'] for row in read_jsonl(tmp_path / 'final/fixture.jsonl')}
    assert states == {'new one', 'new two', 'new three'}
    assert result['complete'] and result['rows'] == 3
    spec = result['suites']['fixture']
    assert spec['excluded_rows'] == 2 and spec['duplicate_states_removed'] == 1 and spec['fewer_than_requested']
    assert spec['training_state_overlap'] == spec['development_state_overlap'] == 0


@pytest.mark.parametrize('changed', ['training', 'development'])
def test_tampered_source_is_rejected_before_new_data_is_requested(tmp_path, monkeypatch, changed):
    module, training, development = setup(tmp_path, monkeypatch)
    target = training if changed == 'training' else development / 'fixture.jsonl'
    write_jsonl(target, [row('tampered source')])
    def no_download(*args, **kwargs):
        pytest.fail('tampered source must fail before requesting any candidates')
    monkeypatch.setattr(module, 'mapped', no_download)
    with pytest.raises(ValueError, match='changed'):
        module.freeze(development, training, tmp_path / 'final')


def test_no_remaining_cases_stays_incomplete_and_existing_panel_is_immutable(tmp_path, monkeypatch):
    module, training, development = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(module, 'mapped', lambda *args, **kwargs: [row('seen in training')])
    with pytest.raises(RuntimeError, match='incomplete'):
        module.freeze(development, training, tmp_path / 'final')
    manifest = json.loads((tmp_path / 'final/manifest.json').read_text())
    assert 'fixture' in manifest['unavailable'] and not manifest['suites']
    with pytest.raises(ValueError, match='immutable'):
        module.freeze(development, training, tmp_path / 'final')
