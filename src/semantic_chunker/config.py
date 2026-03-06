from pydantic_settings import BaseSettings
from pydantic import BaseModel, Field
import uuid

class Chunk(BaseModel):
    category: str
    text: str
    summary: str
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    

class Category(BaseModel):
    name: str
    description: str
    chunks: list[str] = []

class Settings(BaseSettings):
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    openrouter_api_key:str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    
    model_config = {"env_file": ".env"}
    
settings = Settings()