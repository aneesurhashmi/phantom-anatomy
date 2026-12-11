"""Shared formatting for optional model instructions."""


def prepend_instruction(text: str, instruction: str | None) -> str:
    """Put the instruction ahead of the model's existing text."""
    if not instruction:
        return text
    return f"{instruction}\n\n{text}" if text else instruction
