"""Model-agnostic inference adapters for Flow-AI test-time reasoning."""

from __future__ import annotations

import json
import os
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


class GGUFBackend:
    """Direct local inference backend for ``.gguf`` model files via ``llama-server``."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        llama_server_bin: str | Path | None = None,
        ctx_size: int = 2048,
        threads: int | None = None,
        n_gpu_layers: int = 0,
        chat_mode: bool = False,
        startup_timeout: float = 30.0,
        request_timeout: float = 120.0,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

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
        self.request_timeout = float(request_timeout)
        self.port = _pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"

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
        self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._finalizer = weakref.finalize(self, _terminate_process, self._proc)
        self._wait_until_ready(startup_timeout)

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
        messages: Sequence[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
    ) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.model_path.name,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop:
            payload["stop"] = list(stop)
        data = self._post_json("/v1/chat/completions", payload)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {}) or {}
        content = msg.get("content", "") or ""
        if not content and msg.get("reasoning_content"):
            content = str(msg["reasoning_content"])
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
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        n: int = 1,
    ) -> list[GenerationResult]:
        if self.chat_mode:
            return [
                self.chat(
                    [{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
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
                )
            )
        return results

    def score(self, prompt: str, completion: str) -> float:
        return -0.5 if completion.strip() else -10.0

