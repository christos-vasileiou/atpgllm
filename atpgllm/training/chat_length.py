"""Token count of a chat rendered with the tokenizer's own template.

``tokenizer.apply_chat_template(..., tokenize=True)`` returns a list of ids in
transformers 4 and a ``BatchEncoding`` (a mapping with ``input_ids`` and
``attention_mask``) in transformers 5. ``len()`` of the latter is the number of
keys, 2, so a length filter written for transformers 4 silently keeps every
example. Count through :func:`chat_token_count` instead.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, List, Optional


def chat_token_ids(tokenizer, messages: List[dict], tools: Optional[Any] = None, **kwargs) -> List[int]:
    """The token ids of ``messages`` rendered by the chat template, in either transformers version."""
    out = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, **kwargs)
    if isinstance(out, Mapping) or hasattr(out, "keys"):
        out = out["input_ids"]
    return list(out)


def chat_token_count(tokenizer, messages: List[dict], tools: Optional[Any] = None, **kwargs) -> int:
    """Number of tokens of ``messages`` rendered by the chat template."""
    return len(chat_token_ids(tokenizer, messages, tools=tools, **kwargs))
