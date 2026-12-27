"""Day01 / Day02 统一模型接口。"""
from abc import ABC, abstractmethod


class BaseLLM(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], temperature: float = 0.3) -> str:
        """根据包含 role 与 content 的消息列表返回文本。"""
