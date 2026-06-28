"""
llm_backends.py
---------------
Pluggable LLM backends for the code-aware classifier.

All backends share the same interface: call complete(prompt) and get a
string back. The code_classifier selects a backend at runtime.

Supported backends
------------------
OllamaBackend   — local, fully free, no API key required
                  requires: `pip install ollama` and Ollama running locally
                  models: llama3, deepseek-coder, codellama, mistral, ...

GroqBackend     — free cloud API, fast inference
                  requires: `pip install groq` and a free API key from groq.com
                  models: llama-3.1-70b-versatile, mixtral-8x7b-32768, ...

GeminiBackend   — Google Gemini, generous free tier
                  requires: `pip install google-generativeai` and an API key
                  models: gemini-1.5-flash, gemini-1.5-pro

Author: Yanlin Wu
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod


# ─────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────

class LLMBackend(ABC):
    """All backends implement a single method."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """
        Send prompt to the LLM and return the response text.

        Args:
            prompt: Full prompt string (system + user content combined).

        Returns:
            Raw text response from the model.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend identifier for logging."""


# ─────────────────────────────────────────────
# Ollama (local, free)
# ─────────────────────────────────────────────

class OllamaBackend(LLMBackend):
    """
    Calls a locally-running Ollama instance.

    Setup:
        1. Install Ollama: https://ollama.com/download
        2. Pull a model: `ollama pull llama3` or `ollama pull deepseek-coder`
        3. pip install ollama

    No API key or internet connection required after setup.
    """

    def __init__(self, model: str = "llama3"):
        self.model = model

    @property
    def name(self) -> str:
        return f"ollama/{self.model}"

    def complete(self, prompt: str) -> str:
        try:
            import ollama
        except ImportError:
            raise ImportError("Run: pip install ollama")

        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response["message"]["content"]


# ─────────────────────────────────────────────
# Groq (free cloud API)
# ─────────────────────────────────────────────

class GroqBackend(LLMBackend):
    """
    Calls the Groq cloud API — free tier, very fast inference.

    Setup:
        1. Get a free API key at https://console.groq.com
        2. Set env var: export GROQ_API_KEY=your_key
        3. pip install groq
    """

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        api_key: str | None = None,
    ):
        self.model = model
        self._api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Groq API key required. Set GROQ_API_KEY env var or pass api_key."
            )

    @property
    def name(self) -> str:
        return f"groq/{self.model}"

    def complete(self, prompt: str) -> str:
        try:
            from groq import Groq
        except ImportError:
            raise ImportError("Run: pip install groq")

        client = Groq(api_key=self._api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content


# ─────────────────────────────────────────────
# Gemini (existing, free tier)
# ─────────────────────────────────────────────

class GeminiBackend(LLMBackend):
    """
    Calls Google Gemini — already used in classifier.py.

    Setup:
        1. Get a free API key at https://aistudio.google.com
        2. Set env var: export GEMINI_API_KEY=your_key
        3. pip install google-generativeai
    """

    def __init__(
        self,
        model: str = "gemini-1.5-flash",
        api_key: str | None = None,
    ):
        self.model = model
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY env var or pass api_key."
            )

    @property
    def name(self) -> str:
        return f"gemini/{self.model}"

    def complete(self, prompt: str) -> str:
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("Run: pip install google-generativeai")

        genai.configure(api_key=self._api_key)
        model = genai.GenerativeModel(self.model)
        return model.generate_content(prompt).text


# ─────────────────────────────────────────────
# Auto-select: pick the first available backend
# ─────────────────────────────────────────────

def auto_backend() -> LLMBackend:
    """
    Return the first backend that is ready to use.

    Priority: Ollama (free, local) → Groq → Gemini.
    Raises RuntimeError if none are configured.
    """
    # Try Ollama first (no key needed, just needs to be running)
    try:
        import ollama
        ollama.list()  # ping the local server
        return OllamaBackend()
    except Exception:
        pass

    # Try Groq
    if os.environ.get("GROQ_API_KEY"):
        try:
            import groq  # noqa: F401
            return GroqBackend()
        except ImportError:
            pass

    # Try Gemini
    if os.environ.get("GEMINI_API_KEY"):
        try:
            import google.generativeai  # noqa: F401
            return GeminiBackend()
        except ImportError:
            pass

    raise RuntimeError(
        "No LLM backend available. Options:\n"
        "  1. Install Ollama (free, local): https://ollama.com/download\n"
        "  2. Set GROQ_API_KEY and run: pip install groq\n"
        "  3. Set GEMINI_API_KEY and run: pip install google-generativeai"
    )
