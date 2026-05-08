from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """LLM 抽象基类 — 所有模型适配器都必须实现 generate 和 agenerate。"""

    @abstractmethod
    def messages_adapt(self, *args, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def generate(self, *args, **kwargs) -> str:
        raise NotImplementedError

    @abstractmethod
    async def agenerate(self, *args, **kwargs) -> str:
        raise NotImplementedError
