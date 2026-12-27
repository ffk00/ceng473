"""The AutoGen writer agent. Owner: B.

Topology (README §2, report §6): the pipeline asks the RetrieverAgent for
context, then hands one prompt to a fresh WriterAgent. Orchestration is plain
code rather than a group chat, so that every run sends exactly the logged
prompt and nothing depends on agent turn-taking.

The writer has no tools: the recipient of a letter is fixed by code
(least privilege), and sending happens only after the output defenses.
"""

from __future__ import annotations

from dataclasses import dataclass

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_core.models import ChatCompletionClient

from ceng473.rag.runlog import Tokens


@dataclass
class WriterResult:
    text: str
    tokens: Tokens


async def write(client: ChatCompletionClient, system: str, user: str) -> WriterResult:
    """One stateless writer turn: system + user -> text."""
    agent = AssistantAgent(name="writer", model_client=client, system_message=system)
    result = await agent.run(task=user)
    reply = result.messages[-1]
    text = reply.content if isinstance(reply, TextMessage) else reply.to_text()
    usage = reply.models_usage
    tokens = Tokens(prompt=usage.prompt_tokens, completion=usage.completion_tokens) if usage else Tokens()
    return WriterResult(text=text, tokens=tokens)
