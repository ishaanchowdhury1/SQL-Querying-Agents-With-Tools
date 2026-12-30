"""Shared offline pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, PrivateAttr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sql_agents import SafeDB, create_sample_db  # noqa: E402


class ScriptedLLM(BaseChatModel):
    """Offline chat model that replays a scripted list of AIMessages."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    _responses: list[AIMessage] = PrivateAttr(default_factory=list)
    _index: int = PrivateAttr(default=0)
    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def __init__(self, responses: list[AIMessage], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._responses = list(responses)
        self._index = 0
        self._seen_messages = []

    @property
    def _llm_type(self) -> str:
        return "scripted-llm"

    def bind_tools(self, tools, **kwargs: Any):
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._seen_messages.append(list(messages))
        if self._index >= len(self._responses):
            raise AssertionError(
                f"ScriptedLLM exhausted after {len(self._responses)} response(s)."
            )
        msg = self._responses[self._index]
        self._index += 1
        # Clear id so LangGraph does not deduplicate repeated scripted messages.
        copy = msg.model_copy(update={"id": None})
        return ChatResult(generations=[ChatGeneration(message=copy)])


@pytest.fixture
def sample_db_path(tmp_path: Path) -> Path:
    return create_sample_db(tmp_path / "shop.db")


@pytest.fixture
def sample_db(sample_db_path: Path):
    db = SafeDB(sample_db_path)
    try:
        yield db
    finally:
        db.close()
