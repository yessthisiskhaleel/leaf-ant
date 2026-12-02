"""Native reader identities and token budgets for model loading and HTTP validation."""
PAIR_LIMIT = 32_000
REQUEST_LIMIT = 64_000
MODEL = 'Qwen/Qwen2.5-Coder-0.5B'
REVISION = '8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301'
INSTRUCT = 'Qwen/Qwen2.5-1.5B-Instruct'
INSTRUCT_REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
DEFAULT_TEXT_READER = 'Qwen/Qwen3-4B-Instruct-2507'
PRETRAINED_READERS = {
    INSTRUCT: INSTRUCT_REVISION,
    DEFAULT_TEXT_READER: 'cdbee75f17c01a7cc42f958dc650907174af0554',
}


def default_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class ContextOverflow(ValueError):
    def __init__(self, state, largest_pair, request):
        super().__init__(f'max_tokens_exceeded: largest_pair={largest_pair}, request={request}')
        self.detail = dict(reason='max_tokens_exceeded', state_tokens=state,
                           largest_pair_tokens=largest_pair, request_tokens=request,
                           per_question_limit=PAIR_LIMIT, request_limit=REQUEST_LIMIT)


def check_budget(state_length, question_lengths):
    if state_length < 1 or not question_lengths or min(question_lengths) < 1:
        raise ValueError('state and questions must be nonempty')
    largest_pair = state_length + max(question_lengths)
    total = state_length + sum(question_lengths)
    if largest_pair > PAIR_LIMIT or total > REQUEST_LIMIT:
        raise ContextOverflow(state_length, largest_pair, total)
    return total
