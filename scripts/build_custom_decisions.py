"""Build the v1 authored decision pairs and verify them against the protected corpora."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leafant.competition import require_ground_truth, suite_hash
from leafant.data import read_jsonl
from leafant.datasets import XNLI_LABELS, validate_rows
from leafant.format import serialize_state
from scripts.prepare_reader_supplement import sha256


def context_key(state):
    # Compare the same words even if one corpus wraps an utterance in a JSON field.
    if isinstance(state, dict) and len(state) == 1:
        text = next(iter(state.values()))
        if isinstance(text, str):
            state = text
    text = unicodedata.normalize('NFKC', serialize_state(state)).casefold()
    text = ''.join(' ' if unicodedata.category(c)[0] in ('P', 'Z') else c for c in text)
    return ' '.join(text.split())


def corpus_inputs(path):
    manifest = json.loads(path.with_name('data_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('unavailable') or not manifest.get('reader_supplement'):
        raise ValueError('Expected the complete grounded-reader parent corpus')
    # Stream the same ordered JSON list hashed by leafant.checkpoint.fingerprint.
    digest = hashlib.sha256(b'[')
    contexts, vocabulary = set(), defaultdict(set)
    count = 0
    with path.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if count:
                digest.update(b', ')
            digest.update(json.dumps(row, ensure_ascii=False).encode())
            count += 1
            contexts.add(context_key(row['state']))
            if row['task'] in ('massive', 'massive_scenario'):
                vocabulary[row['task']].update(row['questions']['label']['criteria'])
    digest.update(b']')
    if count != manifest['rows'] or digest.hexdigest() != manifest['sha256']:
        raise ValueError('Parent corpus differs from its manifest')
    return contexts, vocabulary, {'rows': count, 'sha256': digest.hexdigest()}


def panel_inputs(panel):
    manifest = json.loads((panel / 'manifest.json').read_text(encoding='utf-8'))
    contexts, count = set(), 0
    for name, spec in manifest['suites'].items():
        rows = read_jsonl(panel / (name + '.jsonl'))
        if len(rows) != spec['rows'] or suite_hash(rows) != spec['sha256']:
            raise ValueError('Panel identity mismatch for ' + name)
        contexts.update(context_key(row['state']) for row in rows)
        count += len(rows)
    if not count:
        raise ValueError('Empty protected panel')
    return contexts, {'suites': len(manifest['suites']), 'rows': count,
                      'manifest_sha256': sha256(panel / 'manifest.json')}


def choice(instructions, labels):
    return dict(type='choice', instructions=instructions,
                criteria={label: label.replace('_', ' ') for label in labels})


def intent_rows(source, vocabulary):
    pairs = read_jsonl(source)
    by_family = defaultdict(list)
    for pair in pairs:
        family, _ = pair['id'].split('/')
        by_family[family].append(pair['id'])
    # Hold out one scenario per distinction, including every language rendering.
    holdout = {random.Random(family).choice(sorted(ids)) for family, ids in by_family.items()}
    rows = []
    for pair in pairs:
        key, labels = pair['id'], pair['labels']
        if len(set(labels)) != 2 or set(pair) != {'id', 'labels', 'en', 'es', 'fr', 'hi'}:
            raise ValueError('Malformed multilingual pair: ' + key)
        rng = random.Random(key)
        intent_vocab = vocabulary['massive']
        if not set(labels) <= intent_vocab:
            raise ValueError('Unknown intent label in ' + key)
        options = labels + rng.sample(sorted(intent_vocab.difference(labels)), 18)
        rng.shuffle(options)
        domains = sorted(vocabulary['massive_scenario'])
        rng.shuffle(domains)
        questions = {'intent': choice('What is the user asking for in utterance?', options),
                     'domain': choice('Which domain does utterance belong to?', domains)}
        for lang in ('en', 'es', 'fr', 'hi'):
            if len(pair[lang]) != 2 or not all(isinstance(t, str) and t.strip() for t in pair[lang]):
                raise ValueError('Missing parallel text for ' + key)
            for label, utterance in zip(labels, pair[lang]):
                domain = label.split('_')[0]
                if domain not in domains:
                    raise ValueError('Unknown domain for ' + label)
                rows.append(dict(state={'utterance': utterance}, questions=questions,
                                 expected={'intent': label, 'domain': domain},
                                 task='custom_intent_domain', language=lang,
                                 group_id='intent/' + key, split='validation' if key in holdout else 'train'))
    return rows


def workflow_rows(source):
    workflows = json.loads(source.read_text(encoding='utf-8'))
    rows = []
    for family, spec in workflows.items():
        choice_prompt, options = spec['choice']
        score_prompt, levels = spec['score']
        questions = {'action': dict(type='choice', instructions=choice_prompt, criteria=options),
                     'check': dict(type='noul', instructions=spec['noul']),
                     'level': dict(type='score', instructions=score_prompt, criteria=levels)}
        for name, pair in spec['pairs'].items():
            if len(pair) != 2 or pair[0][1:] == pair[1][1:]:
                raise ValueError('Missing label contrast in ' + name)
            for state, action, check, level in pair:
                if action not in options or type(check) is not bool or type(level) is not int or not 0 <= level < len(levels):
                    raise ValueError('Invalid typed answer in ' + name)
                rows.append(dict(state=state, questions=questions,
                                 expected={'action': action, 'check': check, 'level': level},
                                 task='custom_workflow', language='en', group_id=f'workflow/{family}/{name}',
                                 split='validation' if family in {'workshop', 'library'} else 'train'))
    return rows


def inference_rows(source):
    rows = []
    for group in read_jsonl(source):
        name = group['id']
        if set(group) != {'id', 'en', 'es', 'fr', 'hi'}:
            raise ValueError('Missing inference rendering in ' + name)
        for lang in ('en', 'es', 'fr', 'hi'):
            hypothesis, *premises = group[lang]
            if len(premises) != len(XNLI_LABELS) or not all(t.strip() for t in [hypothesis, *premises]):
                raise ValueError('Expected a hypothesis and three labelled premises in ' + name)
            for premise, label in zip(premises, ('entailment', 'neutral', 'contradiction')):
                rows.append(dict(state=f'premise: {premise}\nhypothesis: {hypothesis}',
                    questions={'nli': dict(type='choice', instructions='Does the hypothesis follow from the premise?',
                                           criteria=dict.fromkeys(XNLI_LABELS))},
                    expected={'nli': label}, task='custom_inference', language=lang,
                    group_id='inference/' + name,
                    split='validation' if name in {'permission/kiln', 'quantity/choir', 'scope/seedlings'} else 'train'))
    return rows


def build(source, output, corpus, development, independent):
    blocked, vocab, parent_record = corpus_inputs(corpus)
    protected = {'parent_corpus': parent_record}
    for name, panel in [('development', development), ('independent', independent)]:
        contexts, protected[name] = panel_inputs(panel)
        blocked.update(contexts)
    sources = ('intent_pairs.jsonl', 'workflows.json', 'inference_sets.jsonl')
    rows = (intent_rows(source / sources[0], vocab) + workflow_rows(source / sources[1]) +
            inference_rows(source / sources[2]))
    require_ground_truth(rows, 'authored decisions')
    validate_rows(rows, 'authored decisions', reject_duplicates=True)
    keys = [context_key(row['state']) for row in rows]
    if len(set(keys)) != len(keys) or blocked.intersection(keys):
        raise ValueError('Duplicate normalized state or overlap with a protected corpus')
    splits = defaultdict(list)
    group_split = {}
    groups = defaultdict(list)
    for row in rows:
        group, split = row['group_id'], row['split']
        if group_split.setdefault(group, split) != split:
            raise ValueError('A contrast group crosses the split boundary: ' + group)
        groups[group, row['language']].append(row)
        splits[split].append(row)
    for key, variants in groups.items():
        size = 3 if variants[0]['task'] == 'custom_inference' else 2
        answers = {tuple(row['expected'].items()) for row in variants}
        if len(variants) != size or len(answers) != size or any(
                row['questions'] != variants[0]['questions'] for row in variants):
            raise ValueError('Incomplete contrast or answer-dependent options: ' + str(key))
    manifest = dict(format='leafant-authored-decisions/1', authorship='AI-authored synthetic examples',
                    human_language_review=False, normalized_context_overlap=0, protected=protected,
                    source_sha256={p: sha256(source / p) for p in sources},
                    splits={})
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as stage:
        stage = Path(stage)
        for split in ('train', 'validation'):
            records = splits[split]
            random.Random('leafant-custom-v1-' + split).shuffle(records)
            path = stage / (split + '.jsonl')
            path.write_bytes(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records).encode())
            manifest['splits'][split] = dict(rows=len(records), contrast_groups=len({r['group_id'] for r in records}),
                languages=dict(sorted(Counter(r['language'] for r in records).items())),
                tasks=dict(sorted(Counter(r['task'] for r in records).items())),
                decisions=dict(sorted(Counter(q['type'] for r in records for q in r['questions'].values()).items())),
                sha256=sha256(path))
        (stage / 'manifest.json').write_bytes((json.dumps(manifest, indent=2) + '\n').encode())
        for name in ('train.jsonl', 'validation.jsonl', 'manifest.json'):
            (stage / name).replace(output / name)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    dataset = Path(__file__).resolve().parents[1] / 'data' / 'custom-decisions-v1'
    parser.add_argument('--source', type=Path, default=dataset / 'source')
    parser.add_argument('--out', type=Path, default=dataset)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--independent', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.out, args.corpus, args.development, args.independent)['splits'], indent=2))
