"""Offline tests for the LangGraph SQL agent using ScriptedLLM."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from sql_agents import RECURSION_LIMIT, SafeDB, build_agent, run_query
from tests.conftest import ScriptedLLM


def test_agent_answers_using_scripted_tool_calls(sample_db: SafeDB) -> None:
    llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "get_schema", "args": {}, "id": "call_1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute_sql",
                        "args": {
                            "query": (
                                "SELECT COUNT(*) AS count FROM Users "
                                "WHERE id NOT IN (SELECT user_id FROM Orders)"
                            )
                        },
                        "id": "call_2",
                    }
                ],
            ),
            AIMessage(content="2 users have not placed any orders."),
        ]
    )
    agent = build_agent(llm, sample_db)
    steps, final_answer = run_query(agent, "How many users have not placed any orders?")

    assert final_answer == "2 users have not placed any orders."
    assert len(sample_db.log) == 1
    assert sample_db.log[0].ok is True
    assert sample_db.log[0].rows == [(2,)]

    tool_messages = [
        msg
        for node, msgs in steps
        if node == "tools"
        for msg in msgs
        if isinstance(msg, ToolMessage)
    ]
    assert len(tool_messages) == 2
    assert "Orders(" in tool_messages[0].content
    assert "count" in tool_messages[1].content
    assert "2" in tool_messages[1].content


def test_agent_retries_after_sql_error(sample_db: SafeDB) -> None:
    llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute_sql",
                        "args": {"query": "SELECT nonexistent_col FROM Orders"},
                        "id": "call_bad",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute_sql",
                        "args": {
                            "query": "SELECT SUM(amount) AS total FROM Orders WHERE status = 'Completed'"
                        },
                        "id": "call_good",
                    }
                ],
            ),
            AIMessage(content="The total revenue from completed orders is 20000."),
        ]
    )
    agent = build_agent(llm, sample_db)
    steps, final_answer = run_query(agent, "What is the total revenue from completed orders?")

    assert final_answer == "The total revenue from completed orders is 20000."
    assert len(sample_db.log) == 2
    assert sample_db.log[0].ok is False
    assert sample_db.log[1].ok is True
    assert sample_db.log[1].rows == [(20000.0,)]

    # Verify the SQL error message was fed back to the model on the retry turn.
    retry_prompt = llm._seen_messages[1]
    assert any(
        isinstance(m, ToolMessage) and "nonexistent_col" in m.content
        for m in retry_prompt
    )


def test_looping_model_stops_at_recursion_limit(sample_db: SafeDB) -> None:
    repeated = AIMessage(
        content="",
        tool_calls=[{"name": "get_schema", "args": {}, "id": "call_loop"}],
    )
    llm = ScriptedLLM([repeated] * 25)
    agent = build_agent(llm, sample_db)

    with pytest.raises(GraphRecursionError):
        run_query(agent, "Loop forever", recursion_limit=RECURSION_LIMIT)

    # It must have looped multiple times before hitting the limit, not stopped at 1.
    assert len(llm._seen_messages) >= 5
    assert len(llm._seen_messages) <= RECURSION_LIMIT
