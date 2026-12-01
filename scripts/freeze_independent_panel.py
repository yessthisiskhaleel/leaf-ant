"""Freeze official held-out cases excluded from Leaf Ant training and development."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leafant.checkpoint import fingerprint
from leafant.competition import require_ground_truth, suite_hash
from leafant.data import read_jsonl, write_jsonl
from leafant.datasets import mapped, validate_rows
from leafant.format import serialize_state


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def freeze(development, training_data, output, per_suite=1000, per_language=200, seed=20261126):
    development, training_data, output = Path(development), Path(training_data), Path(output)
    if per_suite < 1 or per_language < 1:
        raise ValueError('sample sizes must be positive')
    if output.exists():
        raise ValueError('independent panels are immutable; choose a new output directory')
    original = json.loads((development / 'manifest.json').read_text(encoding='utf-8'))
    if original.get('unavailable') or not original['suites']:
        raise ValueError('a complete verified development panel is required')
    train_manifest = json.loads((training_data.parent / 'data_manifest.json').read_text(encoding='utf-8'))
    training = read_jsonl(training_data)
    if len(training) != train_manifest['rows'] or fingerprint(training, sort_keys=False) != train_manifest['sha256'] or \
            train_manifest.get('unavailable'):
        raise ValueError('training data or its complete manifest changed')
    training_states = {serialize_state(row['state']) for row in training}
    del training
    development_states = set()
    for name, specification in original['suites'].items():
        rows = read_jsonl(development / (name + '.jsonl'))
        if len(rows) != specification['rows'] or suite_hash(rows) != specification['sha256']:
            raise ValueError('development suite changed: ' + name)
        development_states.update(serialize_state(row['state']) for row in rows)
    prohibited = training_states | development_states
    output.mkdir(parents=True)
    result = dict(format='leafant-frozen-suites/1', role='independent final evaluation',
                  selection_uses_model_predictions=False, selection_uses_labels=False,
                  all_languages=original.get('all_languages', False), suites={}, unavailable={})
    provenance = dict(format='leafant-independent-panel/1', selection_seed=seed,
        training_data_sha256=train_manifest['sha256'],
        development_manifest_sha256=hashlib.sha256((development / 'manifest.json').read_bytes()).hexdigest(),
        excluded_training_states=len(training_states), excluded_development_states=len(development_states),
        training_executed=False, model_weights_loaded=False, model_inference_executed=False,
        final_labels_used_for_training=False, competitor_training_contamination_assessed=False,
        test_role='Freeze before finalist selection; do not use final scores to tune that finalist.',
        suites={}, complete=False)
    atomic_json(output / 'manifest.json', result)
    atomic_json(output / 'provenance.json', provenance)
    for name, specification in original['suites'].items():
        try:
            kwargs = {key: specification[key] for key in ['lang', 'options'] if key in specification}
            candidates = mapped(specification['mapper'], specification['split'], limit=None, **kwargs)
            retained, seen, excluded, duplicates = [], set(), 0, 0
            for row in candidates:
                state = serialize_state(row['state'])
                if state in prohibited:
                    excluded += 1
                elif state in seen:
                    duplicates += 1
                else:
                    seen.add(state)
                    retained.append(row)
            rng = random.Random(seed + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
            rng.shuffle(retained)
            requested = per_language if kwargs.get('lang') else per_suite
            rows = retained[:requested]
            require_ground_truth(rows, name)
            validate_rows(rows, name, reject_duplicates=True)
            assert not prohibited.intersection(serialize_state(row['state']) for row in rows)
            write_jsonl(output / (name + '.jsonl'), rows)
            result['suites'][name] = dict(specification, rows=len(rows), questions=sum(len(row['questions']) for row in rows),
                                        sha256=suite_hash(rows), source_role='official held-out remainder')
            provenance['suites'][name] = dict(official_candidate_rows=len(candidates), excluded_rows=excluded,
                duplicate_states_removed=duplicates, eligible_distinct_states=len(retained), requested_rows=requested,
                selected_rows=len(rows), fewer_than_requested=len(rows) < requested,
                training_state_overlap=0, development_state_overlap=0)
            print(name, str(len(rows)) + ' independent states', flush=True)
        except Exception as error:
            result['unavailable'][name] = f'{type(error).__name__}: {error}'
            print(name, 'UNAVAILABLE', type(error).__name__, flush=True)
        atomic_json(output / 'manifest.json', result)
        atomic_json(output / 'provenance.json', provenance)
    provenance.update(complete=not result['unavailable'] and set(result['suites']) == set(original['suites']),
                      rows=sum(spec['rows'] for spec in result['suites'].values()),
                      questions=sum(spec['questions'] for spec in result['suites'].values()))
    atomic_json(output / 'provenance.json', provenance)
    if not provenance['complete']:
        raise RuntimeError('independent panel is incomplete; inspect unavailable suites')
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', required=True)
    parser.add_argument('--training-data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--per-suite', type=int, default=1000)
    parser.add_argument('--per-language', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261126)
    args = parser.parse_args()
    print(json.dumps(freeze(args.development, args.training_data, args.out, args.per_suite, args.per_language, args.seed), indent=2))


if __name__ == '__main__':
    main()
