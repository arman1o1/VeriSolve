"""Shared types, protocols, and deterministic test backends for VeriSolve."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, TypedDict, runtime_checkable


class Message(TypedDict):
    """Single chat message exchanged with a generator backend."""

    role: str
    content: str


@runtime_checkable
class GeneratorBackend(Protocol):
    """Protocol implemented by LLM generation backends."""

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate the assistant's next response given chat history."""
        ...

    def count_tokens(self, text: str) -> int:
        """Return token count for a string."""
        ...


class MockGenerator:
    """Deterministic offline generator backend for tests and dry-run demos."""

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        responder: Callable[[Sequence[Message], float], str] | None = None,
    ) -> None:
        if responses is None and responder is None:
            raise ValueError("Provide either 'responses' or 'responder'.")
        self._responses = list(responses) if responses is not None else []
        self._responder = responder
        self._call_index = 0
        self.calls: list[tuple[list[Message], float]] = []

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        del max_new_tokens, top_p
        copied_messages = [Message(role=m["role"], content=m["content"]) for m in messages]
        self.calls.append((copied_messages, temperature))

        if self._responder is not None:
            return self._responder(copied_messages, temperature)

        if not self._responses:
            return ""
        idx = min(self._call_index, len(self._responses) - 1)
        self._call_index += 1
        return self._responses[idx]

    def count_tokens(self, text: str) -> int:
        return len(text.split())
