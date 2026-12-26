"""SiliconFlow embedding provider.

POSTs to ``<api_base>/v1/embeddings`` (or ``<api_base>/embeddings`` when the
base already ends in ``/v1``) with ``{"model", "input", ...}`` and reads back
``data: [{index, embedding}]``. Text models such as ``BAAI/bge-m3`` take an
array of strings; VL embedding models such as
``Qwen/Qwen3-VL-Embedding-8B`` accept image content objects
``{"image": "data:<mime>;base64,..."}`` in the same list.

SiliconFlow has no ``input_type`` body parameter — NVIDIA-specific extras
from the shared plugin config are filtered out here instead of being
forwarded blindly.
"""

from __future__ import annotations

import asyncio
import base64
import logging

import httpx

from ..exceptions import EmbeddingAPIError
from ._http import post_json
from .base import EmbeddingProvider
from .openai_compatible import _guess_image_mime

logger = logging.getLogger("rag.providers.siliconflow")

#: Body params accepted by SiliconFlow's embeddings endpoint (besides
#: model/input). ``input_type`` is NVIDIA-specific and deliberately absent.
_EXTRA_PARAM_KEYS = frozenset({"dimensions", "user", "truncate"})
_TRUNCATE_DIRECTIONS = frozenset({"left", "right"})


def _embeddings_url(api_base: str) -> str:
    base = api_base.rstrip("/")
    return f"{base}/embeddings" if base.endswith("/v1") else f"{base}/v1/embeddings"


def _sanitize_extra_params(extra_params: dict | None) -> dict:
    """Keep only params SiliconFlow accepts.

    The adapter always builds NVIDIA-style extras (``input_type: passage``,
    ``truncate: END``). ``END`` is not a SiliconFlow truncate direction
    (only ``left`` / ``right``), so drop it instead of sending an invalid
    value; ``input_type`` is dropped unconditionally.
    """
    out: dict = {}
    for key, value in (extra_params or {}).items():
        if key not in _EXTRA_PARAM_KEYS or value in (None, ""):
            continue
        if key == "truncate":
            direction = str(value).strip().lower()
            if direction in _TRUNCATE_DIRECTIONS:
                out[key] = direction
            continue
        if key == "dimensions":
            try:
                dims = int(value)
            except (TypeError, ValueError):
                continue
            if dims > 0:
                out[key] = dims
            continue
        out[key] = str(value)
    return out


class SiliconFlowEmbedding(EmbeddingProvider):
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        dimension: int,
        *,
        batch_size: int = 32,
        concurrency: int = 4,
        timeout: float = 60.0,
        extra_params: dict | None = None,
        supports_image: bool = False,
        transport=None,
    ) -> None:
        if not api_base or not api_key or not model or dimension <= 0:
            raise ValueError("api_base/api_key/model/dimension 必须全部提供")
        self._embeddings_url = _embeddings_url(api_base)
        self._model = model
        self._dimension = dimension
        self._batch_size = max(1, batch_size)
        self._supports_image = supports_image
        self._extra_params = _sanitize_extra_params(extra_params)
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    # -- EmbeddingProvider ------------------------------------------------

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def supports_image(self) -> bool:
        return self._supports_image

    async def embed_text(
        self, texts: list[str], *, input_type: str | None = None
    ) -> list[list[float]]:
        # input_type is accepted for interface parity and ignored: SiliconFlow
        # does not distinguish query/passage inputs.
        if not texts:
            return []
        out: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            out.extend(await self._embed_batch(batch))
        return out

    async def embed_image(self, images: list[bytes]) -> list[list[float]]:
        if not images:
            return []
        if not self._supports_image:
            raise EmbeddingAPIError(f"模型 {self._model} 不支持图片 Embedding")
        inputs = [
            {
                "image": (
                    f"data:{_guess_image_mime(data)};base64,"
                    f"{base64.b64encode(data).decode('ascii')}"
                )
            }
            for data in images
        ]
        out: list[list[float]] = []
        for start in range(0, len(inputs), self._batch_size):
            batch = inputs[start : start + self._batch_size]
            out.extend(await self._embed_batch(batch))
        return out

    async def close(self) -> None:
        await self._client.aclose()

    # -- internals --------------------------------------------------------

    async def _embed_batch(self, inputs: list) -> list[list[float]]:
        body = {"model": self._model, "input": inputs, **self._extra_params}
        async with self._semaphore:
            resp = await post_json(
                self._client,
                self._embeddings_url,
                body,
                error_cls=EmbeddingAPIError,
            )
        try:
            data = resp.json()["data"]
            ordered = sorted(data, key=lambda d: d.get("index", 0))
            vectors = [item["embedding"] for item in ordered]
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise EmbeddingAPIError(
                f"SiliconFlow Embedding 响应格式异常: {resp.text[:200]!r}"
            ) from exc
        if len(vectors) != len(inputs):
            raise EmbeddingAPIError(
                f"SiliconFlow Embedding 返回数量不匹配: 期望 {len(inputs)}，实际 {len(vectors)}"
            )
        for vec in vectors:
            if not isinstance(vec, list) or len(vec) != self._dimension:
                actual = len(vec) if isinstance(vec, list) else type(vec).__name__
                raise EmbeddingAPIError(
                    f"SiliconFlow Embedding 向量维度不匹配: 期望 {self._dimension}，实际 {actual}"
                )
        return vectors
