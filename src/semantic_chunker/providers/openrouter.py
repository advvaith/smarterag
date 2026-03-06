from semantic_chunker.providers.base import LLMClient
from semantic_chunker.config import settings


class OpenRouterClient(LLMClient):
    def __init__(self):
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY not set. Please add it to your .env file.")
        super().__init__(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            model="deepseek/deepseek-v3.2-speciale",
        )
