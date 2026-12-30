"""Model-agnostic inference adapters for Flow-AI test-time reasoning."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F

from flow_ai.training.tokenizer import FlowTokenizer

_THINK_RE = re.compile(r"(?:<\|think\|>|<think>)(.*?)(?:<\|/think\|>|</think>)", re.DOTALL)


def _extract_thinking(text: str) -> str:
    matches = _THINK_RE.findall(text)
    return "\n".join(m.strip() for m in matches if m.strip())


@dataclass
class GenerationResult:
    """Single generated completion with probability and optional thinking telemetry."""

    text: str
    token_ids: list[int]
    mean_logprob: float
    tokens_generated: int
    finish_reason: str = "stop"
    thinking: str = ""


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
    """Inference backend backed by a local ``FlowTransformer`` / ``FlowOmniModel`` and ``FlowTokenizer``."""

    def __init__(
        self,
        model: Any,
        tokenizer: FlowTokenizer,
        device: str = "cpu",
        use_speculative_greedy: bool = True,
        default_effort: str | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.use_speculative_greedy = use_speculative_greedy
        self.default_effort = default_effort

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        n: int = 1,
        effort: str | None = None,
        images: Any = None,
        audio: Any = None,
    ) -> list[GenerationResult]:
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        base_model = getattr(self.model, "transformer", self.model)
        max_allowed = max(1, base_model.config.max_seq_len - len(prompt_ids))
        gen_len = min(max_tokens, max_allowed)
        eos_id = self.tokenizer.eos_id
        active_effort = effort if effort is not None else self.default_effort

        p_tensor = torch.tensor([prompt_ids] * n, dtype=torch.long, device=self.device)
        if (images is not None or audio is not None) and hasattr(self.model, "generate_omni"):
            image_id = self.tokenizer.vocab.get("<|image|>")
            audio_id = self.tokenizer.vocab.get("<|audio|>")
            gen_ids = self.model.generate_omni(
                p_tensor,
                images=images,
                audio=audio,
                image_token_id=image_id,
                audio_token_id=audio_id,
                max_new_tokens=gen_len,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_id,
                effort=active_effort,
            )
            lps = torch.zeros((n, max(0, gen_ids.shape[1] - len(prompt_ids))))
        elif (
            self.use_speculative_greedy
            and n == 1
            and temperature <= 0.0
            and base_model.config.mtp_steps > 0
        ):
            gen_ids, _ = base_model.speculative_generate(
                p_tensor,
                max_new_tokens=gen_len,
                eos_token_id=eos_id,
                effort=active_effort,
            )
            lps = torch.zeros((1, max(0, gen_ids.shape[1] - len(prompt_ids))))
        else:
            res = base_model.generate(
                p_tensor,
                max_new_tokens=gen_len,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_id,
                return_logprobs=True,
                effort=active_effort,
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
                    thinking=_extract_thinking(trimmed_text),
                )
            )
        return results

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        *,
        images: Any = None,
        audio: Any = None,
        audios: Any = None,
        reasoning: str | None = None,
        reasoning_effort: str | None = None,
    ) -> GenerationResult:
        """Chat interface over local FlowTransformer / FlowOmniModel checkpoints."""
        from flow_ai.harness.reasoning import FLOW_UNCENSORED_SYSTEM_PROMPT, parse_flow_reasoning

        eff = (reasoning_effort or self.default_effort or "medium").strip().lower()
        eff_tag = {
            "low": "<|effort_low|>",
            "medium": "<|effort_medium|>",
            "high": "<|effort_high|>",
        }.get(eff, "<|effort_medium|>")

        active_images = images
        active_audio = audio if audio is not None else audios
        parts: list[str] = []
        has_system = any(m.get("role") == "system" for m in messages)
        if not has_system:
            parts.append(f"<|system|>\n{FLOW_UNCENSORED_SYSTEM_PROMPT}\n")
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            is_last_user = role == "user" and idx == len(messages) - 1
            if is_last_user:
                media = ("<|image|>" if active_images is not None else "") + (
                    "<|audio|>" if active_audio is not None else ""
                )
                parts.append(f"<|{role}|>\n{eff_tag}{media}{content}\n")
            else:
                parts.append(f"<|{role}|>\n{content}\n")

        use_think = reasoning == "on" or (reasoning is None and eff != "low")
        open_tag = "<|think|>" if use_think else "<|answer|>"
        prompt = "".join(parts) + f"<|assistant|>{open_tag}"

        res = self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            n=1,
            effort=eff,
            images=active_images,
            audio=active_audio,
        )[0]
        full = f"{open_tag}{res.text}"
        parsed = parse_flow_reasoning(full)
        return GenerationResult(
            text=parsed["answer"] or res.text,
            token_ids=res.token_ids,
            mean_logprob=res.mean_logprob,
            tokens_generated=res.tokens_generated,
            finish_reason=res.finish_reason,
            thinking=parsed["thinking"] or res.thinking,
        )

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


def find_llama_server(explicit_path: str | Path | None = None) -> Path | None:
    """Locate a ``llama-server`` executable from explicit path, env, PATH, or local installs."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    for env_key in ("FLOW_AI_LLAMA_SERVER", "LLAMA_SERVER_BIN"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val))
    which_hit = shutil.which("llama-server")
    if which_hit:
        candidates.append(Path(which_hit))

    local_root = Path.home() / ".local" / "llama-cpp"
    if local_root.is_dir():
        candidates.extend(sorted(local_root.glob("**/llama-server"), reverse=True))
    candidates.extend([Path("/usr/local/bin/llama-server"), Path("/usr/bin/llama-server")])

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)


def _encode_image_part(image_path: str | Path) -> dict[str, Any]:
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _encode_audio_part(audio_path: str | Path) -> dict[str, Any]:
    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    fmt = path.suffix.lstrip(".").lower() or "wav"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}}


class GGUFBackend:
    """Direct local inference backend for ``.gguf`` model files via ``llama-server``."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        mmproj_path: str | Path | None = None,
        llama_server_bin: str | Path | None = None,
        ctx_size: int = 2048,
        threads: int | None = None,
        n_gpu_layers: int = 0,
        chat_mode: bool = False,
        effort: str | None = None,
        reasoning: str | None = None,
        reasoning_budget: int | None = None,
        reasoning_format: str | None = None,
        startup_timeout: float | None = None,
        request_timeout: float = 180.0,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        self.mmproj_path: Path | None = None
        if mmproj_path is not None:
            resolved_mm = Path(mmproj_path).expanduser().resolve()
            if not resolved_mm.is_file():
                raise FileNotFoundError(f"Multimodal projector GGUF not found: {resolved_mm}")
            self.mmproj_path = resolved_mm

        server_bin = find_llama_server(llama_server_bin)
        if server_bin is None:
            raise FileNotFoundError(
                "Could not locate 'llama-server'. Install llama.cpp or set FLOW_AI_LLAMA_SERVER."
            )
        self.server_bin = server_bin
        self.ctx_size = int(ctx_size)
        self.threads = int(threads if threads is not None else min(4, os.cpu_count() or 4))
        self.n_gpu_layers = int(n_gpu_layers)
        self.chat_mode = chat_mode
        self.effort = effort.lower().strip() if effort else None
        self.reasoning = reasoning.lower().strip() if reasoning else None
        self.reasoning_budget = reasoning_budget
        self.request_timeout = float(request_timeout)
        self.port = _pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"

        effective_timeout = (
            float(startup_timeout)
            if startup_timeout is not None
            else (90.0 if self.mmproj_path is not None else 30.0)
        )

        cmd = [
            str(self.server_bin),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-c",
            str(self.ctx_size),
            "-t",
            str(self.threads),
            "-ngl",
            str(self.n_gpu_layers),
            "--no-warmup",
        ]
        if self.mmproj_path is not None:
            cmd.extend(["--mmproj", str(self.mmproj_path)])
        if self.reasoning in ("on", "off", "auto"):
            cmd.extend(["--reasoning", self.reasoning])
        if self.effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
            cmd.extend(["--reasoning-effort", self.effort])
        if self.reasoning_budget is not None:
            cmd.extend(["--reasoning-budget", str(int(self.reasoning_budget))])
        if reasoning_format is not None:
            cmd.extend(["--reasoning-format", reasoning_format])

        self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._finalizer = weakref.finalize(self, _terminate_process, self._proc)
        self._wait_until_ready(effective_timeout)

    def _wait_until_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            assert self._proc is not None
            rc = self._proc.poll()
            if rc is not None:
                err = ""
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"llama-server exited early (code={rc}) loading {self.model_path}: {err[-500:]}"
                )
            try:
                with urllib.request.urlopen(health_url, timeout=0.5) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.1)
        self.close()
        raise TimeoutError(f"llama-server did not become ready within {timeout:.1f}s.")

    def close(self) -> None:
        if hasattr(self, "_finalizer"):
            self._finalizer()
        self._proc = None

    def __enter__(self) -> GGUFBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url=f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            detail = f"{exc} ({body})" if body else str(exc)
            raise RuntimeError(f"GGUF inference request failed: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"GGUF inference request failed: {exc}") from exc

    def tokenize(self, text: str, add_special: bool = True) -> list[int]:
        data = self._post_json("/tokenize", {"content": text, "add_special": add_special})
        return [int(t) for t in data.get("tokens", [])]

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        *,
        images: Sequence[str | Path] | None = None,
        audios: Sequence[str | Path] | None = None,
        reasoning: str | None = None,
        reasoning_effort: str | None = None,
    ) -> GenerationResult:
        formatted_messages = [dict(m) for m in messages]
        media_parts: list[dict[str, Any]] = []
        if images:
            media_parts.extend(_encode_image_part(p) for p in images)
        if audios:
            media_parts.extend(_encode_audio_part(p) for p in audios)

        if media_parts:
            target_idx: int | None = None
            for idx in range(len(formatted_messages) - 1, -1, -1):
                if formatted_messages[idx].get("role") == "user":
                    target_idx = idx
                    break
            if target_idx is None:
                formatted_messages.append({"role": "user", "content": media_parts})
            else:
                cur_content = formatted_messages[target_idx].get("content", "")
                if isinstance(cur_content, list):
                    formatted_messages[target_idx]["content"] = [*cur_content, *media_parts]
                else:
                    parts: list[dict[str, Any]] = []
                    if cur_content:
                        parts.append({"type": "text", "text": str(cur_content)})
                    parts.extend(media_parts)
                    formatted_messages[target_idx]["content"] = parts

        eff = (reasoning_effort or self.effort or "").strip().lower()
        if eff == "auto":
            last_text = ""
            for m in reversed(formatted_messages):
                if m.get("role") == "user":
                    c = m.get("content", "")
                    last_text = c if isinstance(c, str) else json.dumps(c)
                    break
            if media_parts or len(last_text) > 160:
                eff = "high"
            elif len(last_text) > 40:
                eff = "medium"
            else:
                eff = "low"

        payload: dict[str, Any] = {
            "model": self.model_path.name,
            "messages": formatted_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop:
            payload["stop"] = list(stop)
        if eff in ("minimal", "low", "medium", "high"):
            payload["reasoning_effort"] = eff

        active_reasoning = reasoning or self.reasoning
        if active_reasoning == "on":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        elif active_reasoning == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        data = self._post_json("/v1/chat/completions", payload)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {}) or {}
        content = str(msg.get("content", "") or "")
        reasoning_text = str(msg.get("reasoning_content") or "") or _extract_thinking(content)
        if not content and reasoning_text:
            content = reasoning_text
        trimmed, stop_reason = _apply_stop_sequences(content, stop)
        finish = "stop" if stop_reason == "stop" else (choice.get("finish_reason") or "stop")
        usage = data.get("usage") or {}
        tok_count = int(usage.get("completion_tokens", max(1, len(trimmed.split()))))
        return GenerationResult(
            text=trimmed,
            token_ids=[],
            mean_logprob=-0.5,
            tokens_generated=tok_count,
            finish_reason=finish,
            thinking=reasoning_text,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        n: int = 1,
        effort: str | None = None,
        images: Sequence[str | Path] | None = None,
        audios: Sequence[str | Path] | None = None,
        reasoning: str | None = None,
    ) -> list[GenerationResult]:
        if self.chat_mode or images or audios:
            return [
                self.chat(
                    [{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    images=images,
                    audios=audios,
                    reasoning=reasoning or self.reasoning,
                    reasoning_effort=effort or self.effort,
                )
                for _ in range(n)
            ]

        results: list[GenerationResult] = []
        for idx in range(n):
            payload: dict[str, Any] = {
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "n_probs": 1,
                "return_tokens": True,
                "cache_prompt": True,
                "seed": 42 + idx if temperature > 0.0 else 42,
            }
            if stop:
                payload["stop"] = list(stop)
            data = self._post_json("/completion", payload)
            content = str(data.get("content", ""))
            trimmed, stop_reason = _apply_stop_sequences(content, stop)
            stop_type = data.get("stop_type") or ""
            if stop_reason == "stop" or stop_type == "word":
                finish = "stop"
            elif stop_type == "eos" or data.get("stopped_eos"):
                finish = "eos"
            else:
                finish = "length"

            probs = data.get("completion_probabilities") or []
            lps = [float(p["logprob"]) for p in probs if isinstance(p, dict) and "logprob" in p]
            mean_lp = sum(lps) / len(lps) if lps else 0.0
            raw_tokens = data.get("tokens")
            if raw_tokens:
                tok_ids = [int(t) for t in raw_tokens]
            else:
                tok_ids = [int(p["id"]) for p in probs if isinstance(p, dict) and "id" in p]
            tok_count = int(data.get("tokens_predicted", len(tok_ids)))
            results.append(
                GenerationResult(
                    text=trimmed,
                    token_ids=tok_ids,
                    mean_logprob=mean_lp,
                    tokens_generated=tok_count,
                    finish_reason=finish,
                    thinking=_extract_thinking(trimmed),
                )
            )
        return results

    def score(self, prompt: str, completion: str) -> float:
        return -0.5 if completion.strip() else -10.0

