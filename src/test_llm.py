import os
import time

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")

if not api_key:
    raise ValueError("API key is missing")

if not model_name:
    raise ValueError("Model name is missing")

client = genai.Client(api_key=api_key)

print("Selected model:", model_name, flush=True)
print("Sending request...", flush=True)

start = time.perf_counter()

response = client.interactions.create(
    model=model_name,
    input="Explain Python exception handling in three sentences.",
    store=False,
    timeout=60
)

elapsed = time.perf_counter() - start

print("\nGenerated answer:")
print(response.output_text)

print(f"\nResponse time: {elapsed:.2f} seconds")
print("\nLLM connection test passed!")