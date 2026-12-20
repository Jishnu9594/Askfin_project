"""Small open-source LLM backends.

Default: local llama.cpp with a GGUF model (SmolLM2-135M-Instruct by default).
Optional: any OpenAI-compatible endpoint configured through environment
variables.  If no model can be loaded, the app still answers policy questions
with the extractive, grounded policy lines.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("askffin.llm")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "smollm2-135m-instruct-q4_k_m.gguf"

_LOCK = threading.Lock()
_INITIALIZED = False
_LLM: Any | None = None
_MODEL_INFO: dict[str, Any] = {"backend": "none", "model": None, "loaded": False}


class LocalLlamaLLM:
    """llama.cpp chat completion wrapper for a local GGUF file."""

    def __init__(self, model_path: str | Path):
        from llama_cpp import Llama

        path = str(model_path)
        n_threads = int(os.getenv("N_THREADS", str(min(4, os.cpu_count() or 2))))
        self.llm = Llama(
            model_path=path,
            n_ctx=int(os.getenv("N_CTX", "512")),
            n_threads=n_threads,
            n_batch=int(os.getenv("N_BATCH", "256")),
            verbose=False,
        )
        self.model = Path(path).name
        self.path = path
        self.backend = "llama_cpp"

    def complete(self, system: str, user: str, max_tokens: int = 160) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            result = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=0.9,
                stop=["\n"],
            )
            return (result["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            # Fallback for GGUFs without embedded chat metadata.
            prompt = (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            result = self.llm(prompt, max_tokens=max_tokens, temperature=0.0, stop=["<|im_end|>"])
            return (result["choices"][0].get("text") or "").strip()


class RemoteOpenAICompatibleLLM:
    """Optional remote open-source model behind an OpenAI-compatible API."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.backend = "openai_compatible"

    def complete(self, system: str, user: str, max_tokens: int = 160) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return (payload["choices"][0]["message"].get("content") or "").strip()


class FakeLLM:
    """Test double used by the unit tests."""

    def __init__(self, reply: str = "", exc: Exception | None = None):
        self.reply = reply
        self.exc = exc
        self.calls: list[tuple[str, str]] = []
        self.backend = "fake"
        self.model = "fake-model"

    def complete(self, system: str, user: str, max_tokens: int = 160) -> str:
        self.calls.append((system, user))
        if self.exc:
            raise self.exc
        return self.reply


def _load_backend() -> tuple[Any | None, dict[str, Any]]:
    mode = os.getenv("LLM_BACKEND", "auto").lower()
    if mode == "none":
        return None, {"backend": "none", "model": None, "loaded": False}

    model_path = os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    base_url = os.getenv("LLM_BASE_URL", "")

    if mode in {"remote", "openai"} or (mode == "auto" and not Path(model_path).exists() and base_url):
        if not base_url:
            log.warning("LLM_BACKEND=remote but LLM_BASE_URL is not set")
            return None, {"backend": "none", "model": None, "loaded": False}
        model = os.getenv("LLM_MODEL", "gpt-oss:20b")
        timeout = float(os.getenv("LLM_TIMEOUT", "15"))
        llm = RemoteOpenAICompatibleLLM(base_url, model, os.getenv("LLM_API_KEY"), timeout=timeout)
        return llm, {"backend": llm.backend, "model": model, "loaded": True, "base_url": base_url}

    if not Path(model_path).exists():
        log.warning("Local model not found at %s; using extractive policy answers", model_path)
        return None, {"backend": "none", "model": None, "loaded": False, "model_path": model_path}

    try:
        llm = LocalLlamaLLM(model_path)
        return llm, {"backend": llm.backend, "model": llm.model, "loaded": True, "path": model_path}
    except Exception as exc:  # pragma: no cover - depends on native library
        log.exception("Could not load local model: %s", exc)
        return None, {"backend": "none", "model": None, "loaded": False, "error": str(exc)}


def get_llm() -> Any | None:
    global _INITIALIZED, _LLM, _MODEL_INFO
    if not _INITIALIZED:
        with _LOCK:
            if not _INITIALIZED:
                _LLM, _MODEL_INFO = _load_backend()
                _INITIALIZED = True
    return _LLM


def set_llm(llm: Any | None) -> None:
    """Inject a test/fake backend (or None to disable the model)."""
    global _INITIALIZED, _LLM, _MODEL_INFO
    with _LOCK:
        _LLM = llm
        _INITIALIZED = True
        if llm is None:
            _MODEL_INFO = {"backend": "none", "model": None, "loaded": False}
        else:
            _MODEL_INFO = {
                "backend": getattr(llm, "backend", type(llm).__name__),
                "model": getattr(llm, "model", None),
                "loaded": True,
            }


def reset_llm() -> None:
    global _INITIALIZED, _LLM, _MODEL_INFO
    with _LOCK:
        _INITIALIZED = False
        _LLM = None
        _MODEL_INFO = {"backend": "none", "model": None, "loaded": False}


def model_info() -> dict[str, Any]:
    return dict(_MODEL_INFO)
