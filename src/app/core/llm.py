"""Structured LLM boundary. Implementations never return free-form unchecked output."""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredLLM(Protocol):
    async def invoke(
        self,
        schema: type[SchemaT],
        *,
        system: str,
        user: str,
    ) -> SchemaT: ...


class LangChainStructuredLLM:
    """LangChain ``with_structured_output`` behind our own small interface."""

    def __init__(self, model: str, api_key: str, temperature: float = 0.0) -> None:
        self._model = model
        self._api_key = api_key
        self._temperature = temperature

    def _client(self):  # type: ignore[no-untyped-def]
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self._model,
            api_key=self._api_key,
            temperature=self._temperature,
            timeout=60,
            max_retries=1,
        )

    async def invoke(
        self,
        schema: type[SchemaT],
        *,
        system: str,
        user: str,
    ) -> SchemaT:
        from langchain_core.messages import HumanMessage, SystemMessage

        runnable = self._client().with_structured_output(schema)
        result = await runnable.ainvoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
        if not isinstance(result, schema):
            raise TypeError("structured output did not match the requested schema")
        return result
