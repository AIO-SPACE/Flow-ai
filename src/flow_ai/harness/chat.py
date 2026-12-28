"""Multi-turn conversational chat session with seamless tool execution and memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from flow_ai.harness.backend import ModelBackend
from flow_ai.harness.memory import HybridMemoryStore
from flow_ai.harness.tools import ToolRegistry


@dataclass
class ChatTurn:
    role: str  # "user" or "assistant"
    content: str


@dataclass
class ChatReply:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw_generation: str = ""


class FlowChatSession:
    """Interactive multi-turn conversation wrapper for ``FlowTransformer`` or remote backends."""

    def __init__(
        self,
        backend: ModelBackend,
        tools: ToolRegistry | None = None,
        memory: HybridMemoryStore | None = None,
        system_prompt: str = "You are Flow-AI, a helpful, concise small-parameter AI assistant.",
        compact_tool_prompt: bool = True,
        max_history_turns: int = 6,
        max_tool_turns: int = 3,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        self.backend = backend
        self.tools = tools or ToolRegistry.default()
        self.memory = memory
        self.system_prompt = system_prompt
        self.compact_tool_prompt = compact_tool_prompt
        self.max_history_turns = max_history_turns
        self.max_tool_turns = max_tool_turns
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.history: list[ChatTurn] = []

    def reset(self) -> None:
        self.history.clear()

    def build_prompt(self, user_message: str) -> str:
        tool_block = (
            f"Tools: {', '.join(self.tools.names())}."
            if self.compact_tool_prompt
            else f"Available tools:\n{self.tools.describe()}"
        )
        parts = [f"<|system|>\n{self.system_prompt}", tool_block]

        if self.memory is not None and self.memory.count() > 0:
            mem_ctx, _ = self.memory.format_context(user_message, k_episodes=2, k_lessons=1)
            if mem_ctx:
                parts.append(mem_ctx)

        recent = self.history[-(self.max_history_turns * 2) :]
        convo_lines: list[str] = []
        for turn in recent:
            tag = "<|user|>" if turn.role == "user" else "<|assistant|>"
            convo_lines.append(f"{tag}\n{turn.content}")
        convo_lines.append(f"<|user|>\n{user_message}\n<|assistant|>")
        parts.append("\n".join(convo_lines))
        return "\n\n".join(parts)

    def reply(self, user_message: str) -> ChatReply:
        working_prompt = self.build_prompt(user_message)
        tool_calls_log: list[dict[str, Any]] = []
        raw_parts: list[str] = []
        visible_parts: list[str] = []

        for _ in range(self.max_tool_turns + 1):
            gen = self.backend.generate(
                working_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=0.92,
                stop=["<|/tool_call|>", "<|user|>", "<|eos|>"],
                n=1,
            )[0]
            chunk = gen.text
            if "<|tool_call|>" in chunk and "<|/tool_call|>" not in chunk:
                chunk = f"{chunk}<|/tool_call|>"

            raw_parts.append(chunk)
            parsed = self.tools.parse_tool_call(chunk)
            if parsed is None:
                clean = (
                    chunk.replace("<|assistant|>", "")
                    .replace("<|eos|>", "")
                    .replace("<|pad|>", "")
                    .strip()
                )
                if clean:
                    visible_parts.append(clean)
                break

            # Keep any natural text spoken before the tool call
            before_tool = chunk.split("<|tool_call|>", 1)[0].strip()
            if before_tool:
                visible_parts.append(before_tool)

            t_name, t_arg = parsed
            res = self.tools.execute(t_name, t_arg)
            tool_calls_log.append(
                {
                    "name": t_name,
                    "argument": t_arg,
                    "success": res.success,
                    "output": res.output,
                    "error": res.error,
                }
            )
            obs_text = res.output if res.success else f"ERROR: {res.error}"
            obs_block = f"\n<|tool_result|>{obs_text}<|/tool_result|>\n"
            raw_parts.append(obs_block)
            working_prompt = f"{working_prompt}{chunk}{obs_block}"

        final_text = "\n".join(visible_parts).strip()
        if not final_text and tool_calls_log:
            final_text = str(tool_calls_log[-1]["output"])

        self.history.append(ChatTurn(role="user", content=user_message))
        self.history.append(ChatTurn(role="assistant", content=final_text))

        if self.memory is not None and final_text:
            self.memory.add_episode(query=user_message, answer=final_text, success=True, score=1.0)

        return ChatReply(
            text=final_text,
            tool_calls=tool_calls_log,
            raw_generation="".join(raw_parts).strip(),
        )
