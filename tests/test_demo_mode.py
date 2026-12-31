"""Offline tests for DemoLLM and DEMO_QUESTIONS against the real sample DB."""

from __future__ import annotations

import pytest

from sql_agents import DEMO_QUESTIONS, DEMO_SQL, DemoLLM, SafeDB, build_agent, run_query

EXPECTED_ANSWERS = {
    "How many users have not placed any orders?": ("2", [(2,)]),
    "What is the total revenue from completed orders?": ("20,000.00", [(20000.0,)]),
    "Which user has spent the most?": ("Jack", [("Jack", 37000.0)]),
    "Show all pending orders with user names.": (
        "Jack",
        [(1, "Jack", 25000.0, "Pending", "2024-06-02")],
    ),
    "What is the average order amount?": ("20,000.00", [(20000.0,)]),
}


def test_five_demo_questions_defined() -> None:
    assert len(DEMO_QUESTIONS) == 5
    assert set(DEMO_QUESTIONS) == set(DEMO_SQL.keys())
    assert set(DEMO_QUESTIONS) == set(EXPECTED_ANSWERS.keys())


@pytest.mark.parametrize("question", DEMO_QUESTIONS)
def test_demo_question_runs_real_sql_and_returns_expected_answer(
    sample_db: SafeDB, question: str
) -> None:
    agent = build_agent(DemoLLM(), sample_db)
    _, answer = run_query(agent, question)

    expected_substr, expected_rows = EXPECTED_ANSWERS[question]
    assert len(sample_db.log) == 1
    assert sample_db.log[0].ok is True
    assert sample_db.log[0].sql == DEMO_SQL[question]
    assert sample_db.log[0].rows == expected_rows
    assert expected_substr in answer


def test_demo_mode_handles_unrecognized_question(sample_db: SafeDB) -> None:
    agent = build_agent(DemoLLM(), sample_db)
    _, answer = run_query(agent, "What is the weather in Tokyo?")
    assert "scripted" in answer.lower()
    assert len(sample_db.log) == 0
