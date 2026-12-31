"""Offline Streamlit AppTest checks for sql_app.py."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "sql_app.py")


def test_app_loads_in_demo_mode_with_disclosure() -> None:
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert len(at.exception) == 0
    assert any("Scripted demo, no AI model is used" in el.value for el in at.info)
    assert len(at.radio) == 1
    assert "Demo" in at.radio[0].value


def test_example_button_produces_answer_sql_panel_and_table() -> None:
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    btn = next(
        b for b in at.button if b.label == "Which user has spent the most?"
    )
    btn.click().run(timeout=15)

    assert len(at.exception) == 0
    assert any("Jack" in s.value for s in at.success)
    assert any("SQL that ran" in h.value for h in at.subheader)
    assert any("GROUP BY u.id, u.name" in c.value for c in at.code)
    assert len(at.dataframe) >= 1
    df = at.dataframe[0].value
    assert list(df.columns) == ["name", "total_spent"]
    assert df.iloc[0]["name"] == "Jack"
    assert float(df.iloc[0]["total_spent"]) == 37000.0


def test_openai_mode_without_key_shows_clear_message() -> None:
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    at.radio[0].set_value("OpenAI (your own key)").run(timeout=15)
    at.text_input[0].set_value("How many users are there?").run(timeout=15)
    run_btn = next(b for b in at.button if b.label == "Run Query")
    run_btn.click().run(timeout=15)

    assert len(at.exception) == 0
    assert any("OpenAI API key" in err.value for err in at.error)
