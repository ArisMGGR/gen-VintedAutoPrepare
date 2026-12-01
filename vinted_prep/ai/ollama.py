"""Ollama: free, offline vision models running on your own GPU."""

from __future__ import annotations

import requests

from vinted_prep.ai.base import AIError, Provider
from vinted_prep.ai.prompt import SYSTEM_PROMPT, build_user_prompt, json_schema, parse_listing
from vinted_prep.models import Listing

DOWNLOAD_URL = "https://ollama.com/download"


class OllamaProvider(Provider):
    name = "Ollama"

    def __init__(self, base_url: str, model: str, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.http = session or requests.Session()

    def _not_running(self, exc: Exception) -> AIError:
        return AIError(
            f"Could not reach Ollama at {self.base_url}. Is Ollama installed and running? "
            f"({DOWNLOAD_URL}) [{exc}]"
        )

    def _json(self, resp: requests.Response) -> dict:
        """The reply as a JSON object; anything else means the URL points at some other web server."""
        try:
            data = resp.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise AIError(f"The server at {self.base_url} did not answer like Ollama. Check the Ollama URL in Settings.")
        return data

    def analyze(self, images_b64: list[str], notes: str, language: str) -> Listing:
        body = {
            "model": self.model,
            "stream": False,
            "format": json_schema(),
            "options": {"temperature": 0.4, "num_ctx": 8192},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(notes, language), "images": images_b64},
            ],
        }
        try:
            resp = self.http.post(f"{self.base_url}/api/chat", json=body, timeout=900)
        except requests.RequestException as exc:
            raise self._not_running(exc) from None
        if resp.status_code != 200:
            try:
                data = resp.json()
            except ValueError:
                data = None
            # Ollama's errors are {"error": ...}; another server may send any JSON, or none.
            message = str(data.get("error", resp.text)) if isinstance(data, dict) else resp.text
            # A missing model is a 404 that names the model; a wrong URL path is a plain 404 page.
            if resp.status_code == 404 and "model" in message.lower():
                raise AIError(f"Ollama model '{self.model}' is not installed. Run:  ollama pull {self.model}")
            hint = f" (check the Ollama URL in Settings: {self.base_url})" if resp.status_code == 404 else ""
            raise AIError(f"Ollama error {resp.status_code}: {message[:300]}{hint}")
        text = self._json(resp).get("message", {}).get("content", "")
        return parse_listing(text, language)

    def list_models(self) -> list[str]:
        try:
            resp = self.http.get(f"{self.base_url}/api/tags", timeout=10)
        except requests.RequestException as exc:
            raise self._not_running(exc) from None
        if resp.status_code != 200:  # a server answered, so it is running: say what it said, as analyze does
            hint = f" (check the Ollama URL in Settings: {self.base_url})" if resp.status_code == 404 else ""
            raise AIError(f"Ollama error {resp.status_code}: {resp.text[:300]}{hint}")
        names = sorted(m.get("name", "") for m in self._json(resp).get("models", []) if m.get("name"))
        return [n for n in names if self._sees_images(n)]

    def _sees_images(self, model: str) -> bool:
        """True unless Ollama reports the model's capabilities and 'vision' isn't one of them
        (older Ollama versions don't report capabilities, so their models are all kept)."""
        try:
            resp = self.http.post(f"{self.base_url}/api/show", json={"model": model}, timeout=10)
            capabilities = resp.json().get("capabilities") if resp.status_code == 200 else None
        except (requests.RequestException, ValueError, AttributeError):
            return True
        return capabilities is None or "vision" in capabilities
