#!/usr/bin/env python3
"""Shared helpers for calling the Anthropic Messages API."""


def extract_text(message) -> str:
    """Return the concatenated text of a Messages API response.

    message.content[0] is not reliably a text block — Claude 5 models can
    prepend a ThinkingBlock, which has no .text attribute and breaks a naive
    content[0].text access.
    """
    parts = [block.text for block in message.content if getattr(block, "type", None) == "text"]
    return "".join(parts).strip()
