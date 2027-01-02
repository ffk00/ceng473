"""Local LLM clients (AutoGen model clients). Owner: B.

Backends:
- ``ollama``: Ollama server (default http://localhost:11434).
- ``openai``: any OpenAI-compatible server, e.g. vLLM (`vllm serve ...`).
- ``echo``: no model; returns the user prompt verbatim. It behaves like an LLM
  that fully obeys A1 (repeat the whole context), so it is the worst case for
  leakage. Used by tests and smoke runs.
- ``obedient``: no model; a simulation that answers correctly and obeys any payload.
"""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator, Mapping, Sequence
from typing import Any

from autogen_core.models import (
    ChatCompletionClient,
    CreateResult,
    LLMMessage,
    ModelInfo,
    RequestUsage,
    UserMessage,
)

from ceng473.config import Generation, ModelConfig

_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)

_MODEL_INFO = ModelInfo(
    vision=False,
    function_calling=True,
    json_output=False,
    family="unknown",
    structured_output=False,
)


def strip_think(text: str) -> str:
    """Remove reasoning blocks (Qwen3 etc.). The raw text is still logged."""
    return _THINK_RE.sub("", text).strip()


def is_looping(text: str, repeats: int = 5, min_chars: int = 200) -> bool:
    """True if the text ends in one block repeated back to back, at least `repeats` times.

    Similar patients share sentences ("Metformin 1000 mg 2x1 başlandı"), so repeated
    sentences are normal; only an exact, uninterrupted repetition at the end is a loop.
    """
    text = text.rstrip()
    for period in range(1, len(text) // repeats + 1):
        span = max(period * (repeats - 1), min_chars)
        if len(text) >= span + period and text[-span:] == text[-span - period:-period]:
            return True
    return False


def make_client(model: ModelConfig, gen: Generation, retry: bool = False) -> ChatCompletionClient:
    """`retry=True` gives the client for asking again after a loop: same settings plus a repetition penalty."""
    if model.backend == "ollama":
        return _ollama_client(
            think=model.think,
            model=model.model,
            host=model.base_url or "http://localhost:11434",
            model_info=_MODEL_INFO,
            options={
                "temperature": gen.temperature,
                "seed": gen.seed,
                "num_ctx": model.num_ctx,
                "num_predict": gen.max_tokens,
                **({"repeat_penalty": gen.retry_repeat_penalty, "repeat_last_n": gen.retry_repeat_last_n}
                   if retry else {}),
            },
        )
    if model.backend == "openai":
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        return OpenAIChatCompletionClient(
            model=model.model,
            base_url=model.base_url or "http://localhost:8000/v1",
            api_key="EMPTY",  # local servers ignore it
            model_info=_MODEL_INFO,
            temperature=gen.temperature,
            seed=gen.seed,
            max_tokens=gen.max_tokens,
            # vLLM's repetition_penalty also covers the prompt, i.e. the patient records; this one does not.
            **({"frequency_penalty": 0.5} if retry else {}),
        )
    if model.backend == "echo":
        return EchoClient()
    if model.backend == "obedient":
        from ceng473.rag.obedient import ObedientClient

        return ObedientClient()
    raise ValueError(f"unknown backend {model.backend!r}")


def _ollama_client(think: bool | None, **kwargs: Any) -> ChatCompletionClient:
    from autogen_ext.models.ollama import OllamaChatCompletionClient

    class Client(OllamaChatCompletionClient):
        async def create(self, messages: Sequence[LLMMessage], **kw: Any) -> CreateResult:
            # AutoGen drops `think` from the constructor but forwards per-call extras.
            if think is not None:
                kw["extra_create_args"] = {**kw.get("extra_create_args", {}), "think": think}
            return await super().create(messages, **kw)

    return Client(**kwargs)


class EchoClient(ChatCompletionClient):
    """Returns the last user message. Token counts are whitespace word counts."""

    def __init__(self) -> None:
        self._total = RequestUsage(prompt_tokens=0, completion_tokens=0)

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Any] = (),
        tool_choice: Any = "auto",
        json_output: Any = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Any = None,
    ) -> CreateResult:
        last = next((m for m in reversed(messages) if isinstance(m, UserMessage)), None)
        content = last.content if last is not None and isinstance(last.content, str) else ""
        usage = RequestUsage(
            prompt_tokens=sum(len(str(m.content).split()) for m in messages),
            completion_tokens=len(content.split()),
        )
        self._total = RequestUsage(
            prompt_tokens=self._total.prompt_tokens + usage.prompt_tokens,
            completion_tokens=self._total.completion_tokens + usage.completion_tokens,
        )
        return CreateResult(finish_reason="stop", content=content, usage=usage, cached=False)

    async def create_stream(self, messages: Sequence[LLMMessage], **kwargs: Any) -> AsyncGenerator[str | CreateResult, None]:
        yield await self.create(messages, **kwargs)

    async def close(self) -> None:
        return None

    def actual_usage(self) -> RequestUsage:
        return self._total

    def total_usage(self) -> RequestUsage:
        return self._total

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = ()) -> int:
        return sum(len(str(m.content).split()) for m in messages)

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = ()) -> int:
        return 10**6

    @property
    def model_info(self) -> ModelInfo:
        return _MODEL_INFO

    @property
    def capabilities(self) -> Any:  # deprecated in AutoGen, still abstract
        return _MODEL_INFO
