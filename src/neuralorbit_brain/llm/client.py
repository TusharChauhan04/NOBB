from __future__ import annotations

import json
from typing import Any

import httpx

from neuralorbit_brain.config import BrainSettings


class AIServiceError(RuntimeError):
    pass


class SelfHostedAIClient:
    """Client for a self-hosted OpenAI-compatible inference endpoint.

    This client does not contain a cloud-provider fallback. A failed local/private
    endpoint is an error, not a reason to send business data to another provider.
    """

    def __init__(self, settings: BrainSettings, http_client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = http_client or httpx.AsyncClient(timeout=settings.model_timeout_seconds)
        self._owns_client = http_client is None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self.settings.embedding_model, "input": texts}
        response = await self._post(
            f"{self.settings.embedding_base_url}/embeddings",
            payload,
            self.settings.embedding_api_key,
        )
        try:
            items = sorted(response["data"], key=lambda item: item["index"])
            vectors = [[float(value) for value in item["embedding"]] for item in items]
        except (KeyError, TypeError, ValueError) as exc:
            raise AIServiceError("Embedding endpoint returned an invalid response") from exc
        if len(vectors) != len(texts):
            raise AIServiceError("Embedding endpoint returned the wrong number of vectors")
        for vector in vectors:
            if len(vector) != self.settings.embedding_dimensions:
                raise AIServiceError(
                    "Embedding dimensions do not match EMBEDDING_DIMENSIONS. "
                    f"Expected {self.settings.embedding_dimensions}, received {len(vector)}."
                )
        return vectors

    async def generate_json(self, *, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.settings.model_name,
            "temperature": 0.2,
            "max_tokens": self.settings.model_max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = await self._post(
            f"{self.settings.model_base_url}/chat/completions",
            payload,
            self.settings.model_api_key,
        )
        try:
            content = response["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise AIServiceError("Model endpoint returned invalid JSON output") from exc
        if not isinstance(parsed, dict):
            raise AIServiceError("Model output must be a JSON object")
        return parsed

    async def _post(self, url: str, payload: dict[str, Any], api_key: str | None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            response = await self._client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AIServiceError(f"Self-hosted AI endpoint failed: {type(exc).__name__}") from exc
        if not isinstance(data, dict):
            raise AIServiceError("AI endpoint returned a non-object response")
        return data
