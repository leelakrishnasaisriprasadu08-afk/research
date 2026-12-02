"""Lightweight Ollama HTTP client supporting both CPU-friendly base and instruct models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class OllamaStatus:
    """Connection and model availability status for local Ollama."""

    reachable: bool
    models: list[str]
    error: str | None = None


class OllamaClient:
    """Minimal synchronous client for the local Ollama REST API."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def check_health(self) -> OllamaStatus:
        """Check whether Ollama is running and return available model names."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m["name"] for m in data.get("models", []) if "name" in m]
                return OllamaStatus(reachable=True, models=models)
        except Exception as exc:
            return OllamaStatus(reachable=False, models=[], error=str(exc))

    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        keep_alive: str | int = "5m",
        mode: str = "auto",
        num_ctx: int = 4096,
    ) -> str:
        """Run inference against Ollama using /api/chat (instruct) or /api/generate (base)."""
        use_generate = mode == "base" or (
            mode == "auto" and ("base" in model.lower() and "instruct" not in model.lower())
        )

        if use_generate:
            prompt = (
                f"### System\n{system_prompt}\n\n"
                f"### Input\n{user_prompt}\n\n"
                f"### Response\n"
            )
            payload: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {"temperature": temperature, "num_ctx": num_ctx},
            }
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                return resp.json().get("response", "").strip()

        payload = {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "").strip()

    def chat_messages(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        keep_alive: str | int = "5m",
        mode: str = "auto",
        num_ctx: int = 4096,
    ) -> str:
        """Run a multi-turn conversation against Ollama (supports both base and instruct models)."""
        use_generate = mode == "base" or (
            mode == "auto" and ("base" in model.lower() and "instruct" not in model.lower())
        )

        if use_generate:
            history_lines = [f"### System\n{system_prompt}\n"]
            for msg in messages:
                role = "User" if msg.get("role") == "user" else "Teacher"
                history_lines.append(f"### {role}\n{msg.get('content', '')}\n")
            history_lines.append("### Teacher\n")
            payload: dict[str, Any] = {
                "model": model,
                "prompt": "\n".join(history_lines),
                "stream": False,
                "keep_alive": keep_alive,
                "options": {"temperature": temperature, "num_ctx": num_ctx},
            }
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                return resp.json().get("response", "").strip()

        payload = {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
            "messages": [{"role": "system", "content": system_prompt}, *messages],
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "").strip()

    def unload_model(self, model: str) -> bool:
        """Unload a model from memory/VRAM (keep_alive=0)."""
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": model, "prompt": "", "keep_alive": 0},
                )
                return resp.status_code == 200
        except Exception:
            return False
