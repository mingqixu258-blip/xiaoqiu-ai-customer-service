import os
from openai import OpenAI
from .base import BaseLLM
from day04.config import config, model_key


class DeepSeekAdapter(BaseLLM):
    def __init__(self, api_key=None, model=None):
        self.model = model or config.DEEPSEEK_MODEL
        base = os.getenv("BASE_URL", config.BASE_URL)
        self.client = OpenAI(api_key=api_key or model_key(), base_url=base, max_retries=0, timeout=30)

    def chat(self, messages, temperature=0.3):
        result = self.client.chat.completions.create(
            messages=messages, model=self.model, temperature=temperature, max_tokens=260,
            extra_body={"thinking":{"type":"disabled"}})
        return result.choices[0].message.content or ""
