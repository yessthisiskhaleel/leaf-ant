"""Document-local lexical scores for annotated-evidence experiments."""
from collections import Counter
from itertools import accumulate
from math import log
import re


def evidence_state(row):
    ranges = sorted(item['state_chars'] for item in row['evidence'].values())
    return '\n'.join(row['state'][start:end] for start, end in ranges)


def bm25_scores(document, spans, question):
    paragraphs = [re.findall(r'\w+', document[start:end].casefold()) for start, end in spans]
    counts = [Counter(words) for words in paragraphs]
    average_length = sum(map(len, paragraphs)) / len(paragraphs) or 1.0
    terms = sorted(set(re.findall(r'\w+', question.casefold())))
    idf = {}
    for term in terms:
        frequency = sum(term in paragraph for paragraph in counts)
        idf[term] = log(1 + (len(paragraphs) - frequency + .5) / (frequency + .5))
    return [
        sum(idf[term] * paragraph[term] * 2.2
            / (paragraph[term] + 1.2 * (.25 + .75 * len(words) / average_length)) for term in terms)
        for words, paragraph in zip(paragraphs, counts, strict=True)
    ]


def rank_windows(state, instructions, *, limit, window_lines=8, stride_lines=4, excluded=()):
    """Rank overlapping line windows outside caller-provided excluded spans."""
    offsets = list(accumulate(map(len, state.splitlines(keepends=True)), initial=0))
    end = len(offsets) - 1
    windows = [(offsets[i], offsets[min(i + window_lines, end)]) for i in range(0, end, stride_lines)]
    windows = [(left, right) for left, right in windows
               if not any(left < stop and start < right for start, stop in excluded)]
    if not windows:
        return [], 0
    scores = bm25_scores(state, windows, instructions)
    order = sorted(range(len(windows)), key=lambda index: (-scores[index], index))
    return [windows[index] for index in order[:limit]], len(windows)


def join_windows(state, windows):
    """Return the original text in document order and the merged source offsets."""
    spans = []
    for start, end in sorted(windows):
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return '\n\n'.join(state[start:end] for start, end in spans), spans
