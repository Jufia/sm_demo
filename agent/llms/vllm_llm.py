"""vLLM OpenAI-兼容 API 适配器。

通过 OpenAI SDK 调用 vLLM 部署的模型。
默认对接 Qwen2.5-1.5B-Instruct。
"""
import base64
import os
from openai import OpenAI, AsyncOpenAI

from .base_llm import BaseLLM


DEFAULT_VLLM_CONFIG = {
    "api_key": "EMPTY",
    "api_base": "http://0.0.0.0:8888/v1",
    "model": "Qwen2.5-1.5B-Instruct",
}


class VLLMOpenAIModel(BaseLLM):
    """通过 OpenAI 兼容接口调用 vLLM 部署的模型。"""

    def __init__(self, api_base: str | None = None, model_name: str | None = None):
        self.base_url = api_base or DEFAULT_VLLM_CONFIG["api_base"]
        self.api_key = DEFAULT_VLLM_CONFIG["api_key"]
        self.model_name = model_name or DEFAULT_VLLM_CONFIG["model"]

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        self.async_client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    def messages_adapt(
        self,
        query: str,
        image_paths: list[str] | None = None,
        history: list[dict] | None = None,
        system_instruction: str | None = None,
    ) -> list[dict]:
        """将参数组装为 OpenAI messages 格式。"""
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})

        # 单条 user 消息（支持文本+图片）
        content: list[dict] = [{"type": "text", "text": query}]

        if image_paths:
            for path in image_paths:
                if not os.path.exists(path):
                    continue
                with open(path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                ext = os.path.splitext(path)[1].lower()
                mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".png": "image/png", ".gif": "image/gif",
                        ".webp": "image/webp"}.get(ext, "image/jpeg")
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                })

        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": content})
        return messages

    def generate(
        self,
        query: str,
        image_paths: list[str] | None = None,
        history: list[dict] | None = None,
        system_instruction: str | None = None,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=self.messages_adapt(query, image_paths, history, system_instruction),
        )
        return response.choices[0].message.content

    async def agenerate(
        self,
        query: str,
        image_paths: list[str] | None = None,
        history: list[dict] | None = None,
        system_instruction: str | None = None,
    ) -> str:
        response = await self.async_client.chat.completions.create(
            model=self.model_name,
            messages=self.messages_adapt(query, image_paths, history, system_instruction),
        )
        return response.choices[0].message.content
