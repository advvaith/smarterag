from semantic_chunker.providers.base import LLMClient
from semantic_chunker.config import settings


class DeepseekClient(LLMClient):
    def __init__(self):
        if not settings.deepseek_api_key:
            raise ValueError("DEEPSEEK_API_KEY not set. Please add it to your .env file.")
        super().__init__(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model="deepseek-chat",
        )
