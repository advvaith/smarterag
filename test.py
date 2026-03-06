from semantic_chunker.providers.openrouter import OpenRouterClient
from semantic_chunker.providers.deepseek import DeepseekClient
import time

client_start = time.time()
client = (DeepseekClient())
print("Client: ", time.time() - client_start)



categories_start = time.time()
categories = client.categorize(input="jajaj")
print("Categories: ", time.time() - categories_start)


chunks_start = time.time()
chunks = client.chunk(categories=categories)
print("Categories: ", time.time() - chunks_start)

