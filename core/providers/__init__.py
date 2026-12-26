from ..config import SUPPORTED_EMBEDDING_PROVIDERS
from ..exceptions import ConfigurationError
from .base import EmbeddingProvider, RerankResult, RerankerProvider
from .openai_compatible import OpenAICompatibleEmbedding
from .reranker import SiliconFlowReranker
from .siliconflow import SiliconFlowEmbedding


def create_embedding_provider(
    provider: str,
    api_base: str,
    api_key: str,
    model: str,
    dimension: int,
    *,
    batch_size: int = 32,
    concurrency: int = 4,
    timeout: float = 60.0,
    extra_params: dict | None = None,
    supports_image: bool | None = None,
    transport=None,
) -> EmbeddingProvider:
    """Build the embedding provider selected by ``provider``.

    ``openai_compatible`` keeps its historical ``supports_image=True`` default
    when ``supports_image`` is None; ``siliconflow`` defaults to text-only and
    only claims image support when the caller builds the image provider.
    """
    name = (provider or "").strip().lower()
    if name == "openai_compatible":
        kwargs: dict = {}
        if supports_image is not None:
            kwargs["supports_image"] = supports_image
        return OpenAICompatibleEmbedding(
            api_base,
            api_key,
            model,
            dimension,
            batch_size=batch_size,
            concurrency=concurrency,
            timeout=timeout,
            extra_params=extra_params,
            transport=transport,
            **kwargs,
        )
    if name == "siliconflow":
        return SiliconFlowEmbedding(
            api_base,
            api_key,
            model,
            dimension,
            batch_size=batch_size,
            concurrency=concurrency,
            timeout=timeout,
            extra_params=extra_params,
            supports_image=bool(supports_image),
            transport=transport,
        )
    raise ConfigurationError(
        f"不支持的 Embedding 服务类型: {provider}"
        f"（可选: {', '.join(SUPPORTED_EMBEDDING_PROVIDERS)}）"
    )


__all__ = [
    "EmbeddingProvider",
    "OpenAICompatibleEmbedding",
    "RerankResult",
    "RerankerProvider",
    "SiliconFlowEmbedding",
    "SiliconFlowReranker",
    "create_embedding_provider",
]
