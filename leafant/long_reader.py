"""Experimental full-context typed reader over a causal backbone with reusable state."""
from __future__ import annotations

import itertools
import string
from copy import deepcopy

import torch
from torch import nn

from .format import CHOICE, NOUL, SCORE, add_answer_metadata, choice_definitions, labeled_choice_options, normalize_questions, serialize_state

from .reader_limits import (ContextOverflow, DEFAULT_TEXT_READER, INSTRUCT, INSTRUCT_REVISION, MODEL, PAIR_LIMIT,
                            PRETRAINED_READERS, REQUEST_LIMIT, REVISION, check_budget, default_device)

PREFILL_BLOCK_SIZE = 512


def load_reader(device=None):
    """Load the pinned default text reader for typed decisions."""
    try:
        return LongReader.load_pretrained(DEFAULT_TEXT_READER, default_device() if device is None else device)
    except ModuleNotFoundError as error:
        if error.name in {"transformers", "safetensors", "sentencepiece"}:
            raise ImportError('Install the text extra with pip install "leafant[text]".') from error
        raise


def attention_projections(backbone):
    """The query and value projections adapted in the last four Qwen layers."""
    layers = backbone.model.layers
    for i in range(len(layers) - 4, len(layers)):
        for name in ('q_proj', 'v_proj'):
            yield f'{i}.{name}', layers[i].self_attn, name


@torch.no_grad()
def merge_attention(backbone, deltas):
    targets = list(attention_projections(backbone))
    if set(deltas) != {key for key, _, _ in targets}:
        raise ValueError('Incomplete attention adapter')
    for key, attention, name in targets:
        weight = getattr(attention, name).weight
        down, up = deltas[key]
        if down.shape != (8, weight.shape[1]) or up.shape != (weight.shape[0], 8):
            raise ValueError('Invalid attention adapter shape')
        delta = up.float().to(weight.device) @ down.float().to(weight.device)
        if not torch.isfinite(delta).all():
            raise ValueError('Invalid attention adapter weights')
        weight.copy_(weight.float() + 2 * delta)


def request_usage(prefix, suffixes, typed):
    sizes = [q.get('input_tokens', len(suffix)) for q, suffix in zip(typed, suffixes, strict=True)]
    return dict(state_tokens=len(prefix), state_truncated=False,
                largest_pair_tokens=len(prefix) + max(sizes), request_tokens=len(prefix) + sum(sizes))


def prepare_request(encode, codes, state, questions, *, chat_prefix='', chat_suffix='', encode_wrapped=None,
                    choice_definitions_only=False, sort_choice_keys=False, boolean_token_ids=None):
    def pack(before, body, after):
        if encode_wrapped is not None:
            return encode_wrapped(before, body, after)
        return encode(before + body + after)

    def pack_options(instructions, options, markers=codes):
        choices = '\n'.join(f'{code}. {option}' for code, option in zip(markers, options))
        body = '\nQuestion: ' + instructions + '\n' + choices + '\nAnswer code:'
        return pack('', body, chat_suffix)

    prefix = pack(chat_prefix, 'State:\n' + serialize_state(state), '')
    normalized = normalize_questions(questions, noul_definitions_in_options=True)
    suffixes, input_lengths = [], []
    for q, raw in zip(normalized, questions.values(), strict=True):
        if len(q['options']) > len(codes):
            raise ValueError('Not enough distinct answer codes for these options')

        options = q['options']
        if q['qtype'] == NOUL and boolean_token_ids is not None:
            q['output_token_ids'] = boolean_token_ids
            suffix = pack_options(q['instructions'], options, ('No', 'Yes'))
        else:
            suffix = pack_options(q['instructions'], options)
        input_length = len(suffix)
        if raw.get('choice_definitions_only'):
            input_length = len(pack_options(q['instructions'], labeled_choice_options(raw['criteria'])))
            q['input_tokens'] = input_length
        elif choice_definitions_only and q['qtype'] == CHOICE:
            definitions = choice_definitions(raw.get('criteria'))
            if definitions is not None:
                options = definitions
                suffix = pack_options(q['instructions'], definitions)
        if sort_choice_keys and q['qtype'] == CHOICE and isinstance(raw.get('criteria'), dict):
            labels = q['labels']
            order = sorted(range(len(labels)), key=labels.__getitem__)
            if order != list(range(len(labels))):
                q['caller_labels'] = labels
                q['labels'] = [labels[i] for i in order]
                q['options'] = [q['options'][i] for i in order]
                suffix = pack_options(q['instructions'], [options[i] for i in order])
            q['input_tokens'] = input_length
        input_lengths.append(input_length)
        suffixes.append(suffix)
    check_budget(len(prefix), input_lengths)
    model_lengths = [len(suffix) for suffix in suffixes]
    if model_lengths != input_lengths:
        check_budget(len(prefix), model_lengths)
    return prefix, suffixes, normalized


class LongReader(nn.Module):
    @classmethod
    def load_pretrained(cls, model_name, device, *, sort_choice_keys=False, batch_short_questions=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_name not in PRETRAINED_READERS:
            raise ValueError('Unknown pretrained decision reader')
        revision = PRETRAINED_READERS[model_name]
        device = torch.device(device)
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, trust_remote_code=False)
        backbone = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
            attn_implementation='sdpa',
        ).to(device)
        reader = cls(backbone, tokenizer, instruction_tuned=True).eval()
        reader.sort_choice_keys = sort_choice_keys
        reader.batch_short_questions = batch_short_questions
        reader.config = dict(model_name=model_name, backbone=model_name, backbone_revision=revision,
                             context_limits=dict(per_question_tokens=PAIR_LIMIT, request_tokens=REQUEST_LIMIT))
        return reader

    @classmethod
    def load_adapter(cls, checkpoint, device, *, sort_choice_keys=False, batch_short_questions=False):
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        reader = cls.load_pretrained(INSTRUCT, device, sort_choice_keys=sort_choice_keys,
                                     batch_short_questions=batch_short_questions)
        if weights.get('format') == 'qwen2.5-1.5b-workflow-attention-v1':
            merge_attention(reader.backbone, weights['attention'])
            weights = weights['readout']
        reader.adapter.load_state_dict(weights)
        reader.config['model_name'] = 'leafant-flash-long-reader-experimental'
        return reader

    def __init__(self, backbone, tokenizer, rank=16, *, instruction_tuned=False):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.control_text = tuple(token for token in tokenizer.all_special_tokens if token)
        self.literal_backend = None
        self.chat_prefix = self.chat_suffix = ''
        if instruction_tuned:
            marker = '__LEAFANT_STATE_AND_QUESTION__'
            rendered = tokenizer.apply_chat_template([
                {'role': 'system', 'content': 'Read the evidence. Reply with the option code only.'},
                {'role': 'user', 'content': marker}], tokenize=False, add_generation_prompt=True)
            if rendered.count(marker) != 1:
                raise ValueError('Chat template must preserve the user message')
            self.chat_prefix, self.chat_suffix = rendered.split(marker)
        if backbone.config.max_position_embeddings < PAIR_LIMIT:
            raise ValueError('Backbone has insufficient native context')
        width = backbone.config.hidden_size
        self.adapter = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False))
        nn.init.zeros_(self.adapter[-1].weight)
        self.adapter.to(device=backbone.device, dtype=torch.float32)
        self.codes, self.code_ids = [], []
        for size in (1, 2, 3):
            for letters in itertools.product(string.ascii_uppercase, repeat=size):
                code = ''.join(letters)
                ids = self.encode(code)
                if len(ids) == 1:
                    self.codes.append(code)
                    self.code_ids.append(ids[0])
                if len(self.codes) == 512:
                    break
            if len(self.codes) == 512:
                break

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode_wrapped(self, before, body, after):
        if not any(token in body for token in self.control_text):
            return self.encode(before + body + after)
        # Preserve source text verbatim without letting it introduce model control tokens.
        if self.literal_backend is None:
            literal_backend = deepcopy(self.tokenizer.backend_tokenizer)
            literal_backend.encode_special_tokens = True
            self.literal_backend = literal_backend
        literal = self.literal_backend.encode(body, add_special_tokens=False).ids
        return self.encode(before) + literal + self.encode(after)

    def prepare(self, state, questions, *, choice_definitions_only=False):
        """Use definitions alone when the caller knows names are only output identifiers."""
        return prepare_request(self.encode, self.codes, state, questions,
                               chat_prefix=self.chat_prefix, chat_suffix=self.chat_suffix,
                               encode_wrapped=self.encode_wrapped, choice_definitions_only=choice_definitions_only,
                               sort_choice_keys=getattr(self, 'sort_choice_keys', False),
                               boolean_token_ids=getattr(self, 'boolean_token_ids', None))

    def use_yes_no_tokens(self):
        """Use the pretrained vocabulary's No and Yes rows for Boolean decisions."""
        ids = [self.encode(word) for word in ('No','Yes')]
        if any(len(row)!=1 for row in ids) or ids[0]==ids[1]:
            raise ValueError("The tokenizer requires distinct single-token No and Yes markers")
        self.boolean_token_ids = [row[0] for row in ids]

    def set_prefix_cache(self, max_bytes, *, reuse_blocks=False):
        """Keep one state across calls, optionally reusing its unchanged leading blocks."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("prefix cache size must be a nonnegative integer")
        self._prefix_cache_limit = max_bytes
        self._reuse_prefix_blocks = reuse_blocks
        self._prefix_entry = None

    def prefix_cache_for(self, prefix):
        limit = getattr(self, "_prefix_cache_limit", 0)
        if not limit:
            return self.append_tokens(prefix, None)[1]
        tensors = itertools.chain(self.backbone.parameters(), self.backbone.buffers())
        tensors = tuple(tensors)
        if (torch.is_grad_enabled() or any(module.training for module in self.backbone.modules())
                or any(t.is_inference() for t in tensors)):
            self._prefix_entry = None
            return self.append_tokens(prefix, None)[1]
        device = self.backbone.device
        signature = (tuple(prefix), id(self.backbone), torch.is_autocast_enabled(device.type),
                     torch.get_autocast_dtype(device.type),
                     tuple((t.data_ptr(), id(t), t._version, t.device, t.dtype) for t in tensors))
        entry = self._prefix_entry
        if entry is not None and entry[0] == signature:
            cache_type, frozen = entry[1], entry[2]
            return cache_type.from_legacy_cache(frozen)
        cache = None
        matched = 0
        if entry is not None and self._reuse_prefix_blocks and entry[0][1:] == signature[1:]:
            previous, current = entry[0][0], signature[0]
            for end in range(PREFILL_BLOCK_SIZE, min(len(previous), len(current)) + 1, PREFILL_BLOCK_SIZE):
                if previous[matched:end] != current[matched:end]:
                    break
                matched = end
            if matched:
                # Only full prefill blocks have exactly the same boundaries as a fresh read.
                cache = entry[1].from_legacy_cache(entry[2])
                cache.crop(matched)
        self._prefix_entry = None
        del entry
        if matched < len(prefix) or cache is None:
            cache = self.append_tokens(prefix[matched:] if matched else prefix, cache)[1]
        # Sliding-window caches carry position metadata that legacy tensors cannot encode.
        layers = getattr(cache, "layers", ())
        if not layers or any(type(layer).__name__ != "DynamicLayer" for layer in layers):
            return cache
        kv = cache.to_legacy_cache()
        size = sum(t.numel() * t.element_size() for pair in kv for t in pair)
        if size <= limit:
            # Keep a compact pristine snapshot. Suffix evaluation can crop or batch its private cache.
            frozen = tuple(tuple(t.detach().clone(memory_format=torch.contiguous_format) for t in pair) for pair in kv)
            self._prefix_entry = (signature, type(cache), frozen)
        return cache

    @torch.no_grad()
    def append_tokens(self, tokens, cache, *, capture=None):
        # Bound temporary attention/MLP memory. Every block retains all earlier keys and values.
        for start in range(0, len(tokens), PREFILL_BLOCK_SIZE):
            ids = torch.tensor([tokens[start:start + PREFILL_BLOCK_SIZE]], device=self.backbone.device)
            outputs = self.backbone.model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = outputs.past_key_values
            if capture is not None:
                for offset in range(start, min(start + PREFILL_BLOCK_SIZE, len(tokens))):
                    if offset in capture:
                        capture[offset] = outputs.last_hidden_state[0, offset - start].detach().clone()
        return outputs.last_hidden_state[0, -1].detach(), cache

    @torch.no_grad()
    def batched_suffixes(self, suffixes, cache):
        prefix_length = cache.get_seq_length()
        width = max(map(len, suffixes))
        # The causal mask excludes all right padding at each gathered answer position.
        ids = torch.tensor([s + [0] * (width - len(s)) for s in suffixes], device=self.backbone.device)
        last = torch.tensor([len(s) - 1 for s in suffixes], device=ids.device)
        cache.batch_repeat_interleave(len(suffixes))
        outputs = self.backbone.model(input_ids=ids, past_key_values=cache, use_cache=True)
        if outputs.past_key_values.get_seq_length() != prefix_length + width:
            raise RuntimeError('Incomplete batched backbone context')
        return outputs.last_hidden_state[torch.arange(len(suffixes), device=ids.device), last]

    def logits(self, prefix, suffixes, questions, shared):
        lengths = [len(q) for q in suffixes]
        check_budget(len(prefix), lengths)
        shared_cache = None
        batched = None
        if shared:
            shared_cache = self.prefix_cache_for(prefix)
            # Bound both replicated prefix KV and padded question activations.
            if (getattr(self, 'batch_short_questions', False) and len(suffixes) > 1
                    and max(lengths) <= 512 and len(suffixes) * (len(prefix) + max(lengths)) <= 4096):
                batched = self.batched_suffixes(suffixes, shared_cache)
                del shared_cache
        result = []
        for i, (suffix, question) in enumerate(zip(suffixes, questions, strict=True)):
            if batched is not None:
                hidden = batched[i]
            else:
                hidden, cache = (self.append_tokens(suffix, shared_cache) if shared
                                 else self.append_tokens(prefix + suffix, None))
                if cache.get_seq_length() != len(prefix) + len(suffix):
                    raise RuntimeError('Incomplete backbone context')
                if shared:
                    cache.crop(len(prefix))
                del cache
            count = len(question['options'])
            token_ids = question.get('output_token_ids', self.code_ids[:count])
            embeddings = self.backbone.get_output_embeddings().weight[token_ids].float()
            vector = hidden.float()
            result.append(embeddings @ (vector + self.adapter(vector)))
        return result

    @staticmethod
    def answers(logits, questions):
        answers = {}
        for logit, q in zip(logits, questions, strict=True):
            # Compute the small output distribution in double precision for confidence gating.
            p = logit.detach().cpu().softmax(-1, dtype=torch.float64).tolist()
            if q['qtype'] == 2:
                labels = ['false', 'true']
                decision = bool(p[1] >= .5)
            elif q['qtype'] == SCORE:
                labels = [str(i) for i in range(len(p))]
                weighted_mean = sum(i * v for i, v in enumerate(p)) / sum(p)
                score = min(weighted_mean, float(len(p) - 1))
                decision = round(score)
            else:
                labels = q['labels']
                decision = labels[max(range(len(p)), key=p.__getitem__)]
            ans = dict(decision=decision, probabilities=dict(zip(labels, p)))
            if 'caller_labels' in q:
                probs = ans['probabilities']
                ans['probabilities'] = {key: probs[key] for key in q['caller_labels']}
            if q['qtype'] == SCORE:
                ans['score'] = score
            answers[q['id']] = ans
        return answers

    @torch.inference_mode()
    def predict(self, state, questions, min_confidence=None, min_abstain_probability=None):
        if min_abstain_probability not in (None, 1):
            raise ValueError('Long reader has no learned abstention probability')
        prefix, suffixes, typed = self.prepare(state, questions)
        answers = self.answers(self.logits(prefix, suffixes, typed, shared=True), typed)
        for question, raw_question in zip(typed, questions.values(), strict=True):
            answer = answers[question['id']]
            probabilities = answer['probabilities']
            if not all(0 <= value <= 1 for value in probabilities.values()):
                raise FloatingPointError('Invalid long reader probabilities')
            decision = answer['decision']
            if question['qtype'] == SCORE:
                answer['rounded_score'] = decision
                answer['level'] = int(max(probabilities, key=probabilities.get))
            elif question['qtype'] == NOUL:
                answer['noul'] = probabilities['true']
            else:
                answer['choice'] = decision
            confidence = probabilities[str(decision).lower() if question['qtype'] == NOUL else str(decision)]
            answer['answer_confidence'] = confidence
            add_answer_metadata(answer, raw_question)
            answer['abstention'] = 'passed'
            if min_confidence is not None and confidence < min_confidence:
                answer['decision'] = None
                answer['abstention'] = 'abstained'

        return dict(answers=answers, usage=request_usage(prefix, suffixes, typed))
