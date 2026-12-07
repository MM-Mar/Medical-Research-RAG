from __future__ import annotations
from functools import lru_cache
from typing import Any
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from app.config import settings
from app.infra.logger import logger


class LLMClient:
    def __init__(self, model: str | None = None, temperature: float = 0.1) -> None:
        self.model = model or settings.llm.deepseek_model
        self.temperature = temperature
        self._llm = ChatDeepSeek(
            model=self.model, api_key=settings.llm.deepseek_api_key,
            temperature=temperature, timeout=settings.llm.llm_timeout, max_retries=0,
        )

    @property
    def provider(self) -> str:
        return settings.llm.llm_provider

    @retry(reraise=True, stop=stop_after_attempt(settings.llm.llm_max_retries),
           wait=wait_exponential(multiplier=1, min=1, max=10),
           retry=retry_if_exception_type((TimeoutError, ConnectionError)))
    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        logger.debug(f'LLM invoke model={self.model} msgs={len(messages)}')
        return self._llm.invoke(messages, **kwargs)

    async def ainvoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        logger.debug(f'LLM ainvoke model={self.model} msgs={len(messages)}')
        return await self._llm.ainvoke(messages, **kwargs)

    def invoke_prompt(self, system: str, user: str, **kwargs: Any) -> str:
        msgs: list[BaseMessage] = []
        if system:
            msgs.append(SystemMessage(content=system))
        msgs.append(HumanMessage(content=user))
        resp = self.invoke(msgs, **kwargs)
        return resp.content or ''


class ReasonerLLM(LLMClient):
    def __init__(self, temperature: float = 0.0) -> None:
        super().__init__(model=settings.llm.deepseek_model_r1, temperature=temperature)


@lru_cache(maxsize=2)
def get_llm(model: str | None = None) -> LLMClient:
    if model and 'reasoner' in model.lower():
        return ReasonerLLM()
    return LLMClient(model=model)
