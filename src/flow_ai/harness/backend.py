"""Model-agnostic inference adapters for Flow-AI test-time reasoning."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.tokenizer import FlowTokenizer


@dataclass
class GenerationResult:
    """Single generated completion with probability telemetry."""

    text: str
    token_ids: list[int]
    mean_logprob: float
    tokens_generated: int
    finish_reason: str = "stop"


class ModelBackend(Protocol):
    """Protocol implemented by local FlowTransformer or remote LLM backends."""

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        n: int = 1,
    ) -> list[GenerationResult]: ...

    def score(self, prompt: str, completion: str) -> float: ...


def _apply_stop_sequences(text: str, stop: Sequence[str] | None) -> tuple[str, str]:
    if not stop:
        return text, "length"
    earliest: int | None = None
    for s in stop:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], "stop"
    return text, "length"


class FlowModelBackend:
    """Inference backend backed by a local ``FlowTransformer`` and ``FlowTokenizer``."""

    def __init__(
        self,
        model: FlowTransformer,
        tokenizer: FlowTokenizer,
        device: str = "cpu",
        use_speculative_greedy: bool = True,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.use_speculative_greedy = use_speculative_greedy

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        n: int = 1,
    ) -> list[GenerationResult]:
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        max_allowed = max(1, self.model.config.max_seq_len - len(prompt_ids))
        gen_len = min(max_tokens, max_allowed)
        eos_id = self.tokenizer.eos_id

        p_tensor = torch.tensor([prompt_ids] * n, dtype=torch.long, device=self.device)
        if (
            self.use_speculative_greedy
            and n == 1
            and temperature <= 0.0
            and self.model.config.mtp_steps > 0
        ):
            gen_ids, _ = self.model.speculative_generate(
                p_tensor, max_new_tokens=gen_len, eos_token_id=eos_id
            )
            lps = torch.zeros((1, max(0, gen_ids.shape[1] - len(prompt_ids))))
        else:
            res = self.model.generate(
                p_tensor,
                max_new_tokens=gen_len,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_id,
                return_logprobs=True,
            )
            assert isinstance(res, tuple)
            gen_ids, lps = res

        results: list[GenerationResult] = []
        p_len = len(prompt_ids)
        for row_idx in range(gen_ids.shape[0]):
            comp_ids = gen_ids[row_idx, p_len:].tolist()
            finish = "length"
            if eos_id in comp_ids:
                eos_pos = comp_ids.index(eos_id)
                comp_ids = comp_ids[:eos_pos]
                finish = "eos"

            raw_text = self.tokenizer.decode(comp_ids, skip_special_tokens=False)
            trimmed_text, stop_reason = _apply_stop_sequences(raw_text, stop)
            if stop_reason == "stop":
                finish = "stop"

            n_tok = len(comp_ids)
            if n_tok > 0 and lps.shape[1] >= n_tok:
                mean_lp = float(lps[row_idx, :n_tok].mean().item())
            else:
                mean_lp = 0.0

            results.append(
                GenerationResult(
                    text=trimmed_text,
                    token_ids=comp_ids,
                    mean_logprob=mean_lp,
                    tokens_generated=n_tok,
                    finish_reason=finish,
                )
            )
        return results

    @torch.no_grad()
    def score(self, prompt: str, completion: str) -> float:
        p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        c_ids = self.tokenizer.encode(completion, add_bos=False, add_eos=False)
        if not c_ids:
            return 0.0
        full = (p_ids + c_ids)[: self.model.config.max_seq_len]
        if len(full) < 2:
            return 0.0
        inp = torch.tensor([full[:-1]], dtype=torch.long, device=self.device)
        tgt = torch.tensor([full[1:]], dtype=torch.long, device=self.device)
        out = self.model(inp)
        log_probs = F.log_softmax(out.logits.float(), dim=-1)
        tok_lps = torch.gather(log_probs, dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        start_idx = max(0, len(p_ids) - 1)
        comp_lps = tok_lps[0, start_idx:]
        if comp_lps.numel() == 0:
            return 0.0
        return float(comp_lps.mean().item())


class OpenAICompatibleBackend:
    """Zero-dependency HTTP client for OpenAI-compatible APIs (Ollama, vLLM, OpenAI, etc.)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "empty",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        n: int = 1,
    ) -> list[GenerationResult]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": n,
        }
        if stop:
            payload["stop"] = list(stop)

        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Inference request to {self.base_url} failed: {exc}") from exc

        out: list[GenerationResult] = []
        for choice in data.get("choices", []):
            content = choice.get("message", {}).get("content", "") or ""
            trimmed, _ = _apply_stop_sequences(content, stop)
            out.append(
                GenerationResult(
                    text=trimmed,
                    token_ids=[],
                    mean_logprob=-0.5,
                    tokens_generated=max(1, len(trimmed.split())),
                    finish_reason=choice.get("finish_reason", "stop") or "stop",
                )
            )
        return out

    def score(self, prompt: str, completion: str) -> float:
        # Remote chat APIs rarely expose completion logprobs cleanly; return length-neutral prior.
        return -0.5 if completion.strip() else -10.0
