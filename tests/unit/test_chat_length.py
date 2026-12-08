"""chat_token_count counts tokens whether apply_chat_template returns ids or a BatchEncoding."""
from atpgllm.training.chat_length import chat_token_count, chat_token_ids


class _ListTokenizer:
    """transformers 4: tokenize=True returns the ids."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, **kwargs):
        assert tokenize
        return list(range(7 * len(messages)))


class _Encoding(dict):
    """A BatchEncoding stand-in: a mapping whose len() is the number of keys."""


class _MappingTokenizer:
    """transformers 5: tokenize=True returns a BatchEncoding with input_ids and attention_mask."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, **kwargs):
        assert tokenize
        ids = list(range(7 * len(messages)))
        return _Encoding(input_ids=ids, attention_mask=[1] * len(ids))


MESSAGES = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "tool", "content": "c"}]


def test_counts_tokens_from_a_list():
    assert chat_token_count(_ListTokenizer(), MESSAGES) == 21


def test_counts_tokens_from_a_batch_encoding_not_its_keys():
    tokenizer = _MappingTokenizer()
    assert len(tokenizer.apply_chat_template(MESSAGES, tokenize=True)) == 2  # the old bug
    assert chat_token_count(tokenizer, MESSAGES) == 21
    assert chat_token_ids(tokenizer, MESSAGES)[:3] == [0, 1, 2]


def test_passes_template_kwargs_through():
    seen = {}

    class _Spy(_ListTokenizer):
        def apply_chat_template(self, messages, tools=None, tokenize=False, **kwargs):
            seen.update(kwargs, tools=tools)
            return super().apply_chat_template(messages, tools=tools, tokenize=tokenize)

    chat_token_count(_Spy(), MESSAGES, tools=["t"], add_generation_prompt=True)
    assert seen == {"add_generation_prompt": True, "tools": ["t"]}
