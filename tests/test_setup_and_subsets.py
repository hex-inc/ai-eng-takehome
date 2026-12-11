"""Tests for eval subsets, API key lookup, the database check and the trace page."""

from pathlib import Path

import pytest

from evaluation.evaluate import EvalCase, select_cases
from evaluation.trace_viewer import build_report, render_steps
from framework.database import DatabaseNotReadyError, check_database
from framework.llm import API_KEY_ENV_VAR, MissingApiKeyError, resolve_api_key

CASES = [
    EvalCase(prompt=f"question {i}", gold_query=f"SELECT {i} FROM s{i % 3}.t") for i in range(20)
]


def test_select_cases_returns_everything_by_default() -> None:
    assert select_cases(CASES) == CASES


def test_limit_samples_reproducibly_and_keeps_file_order() -> None:
    first = select_cases(CASES, limit=5, seed=1)
    assert first == select_cases(CASES, limit=5, seed=1)
    assert len(first) == 5
    assert first == sorted(first, key=CASES.index)
    assert first != CASES[:5]
    assert first != select_cases(CASES, limit=5, seed=2)


@pytest.mark.parametrize("limit", [0, -1])
def test_limit_below_one_is_rejected(limit: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        select_cases(CASES, limit=limit)


def test_filter_matches_prompt_or_gold_query_before_limit() -> None:
    assert select_cases(CASES, text_filter="QUESTION 7") == [CASES[7]]
    by_schema = select_cases(CASES, text_filter="s1.t")
    assert by_schema == [c for c in CASES if "s1.t" in c.gold_query]
    assert len(select_cases(CASES, text_filter="s1.t", limit=2)) == 2


def test_api_key_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f'# comment\nexport {API_KEY_ENV_VAR}="from-file"\n')
    monkeypatch.delenv(API_KEY_ENV_VAR, raising=False)
    assert resolve_api_key(None, env_file) == "from-file"
    monkeypatch.setenv(API_KEY_ENV_VAR, "from-env")
    assert resolve_api_key(None, env_file) == "from-env"
    assert resolve_api_key("from-flag", env_file) == "from-flag"


def test_missing_api_key_says_where_to_put_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV_VAR, raising=False)
    with pytest.raises(MissingApiKeyError, match=API_KEY_ENV_VAR):
        resolve_api_key(None, tmp_path / ".env")


def test_lfs_pointer_is_reported_with_the_fix(tmp_path: Path) -> None:
    zip_path = tmp_path / "hecks.duckdb.zip"
    zip_path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
    with pytest.raises(DatabaseNotReadyError, match="git lfs pull"):
        check_database(tmp_path / "hecks.duckdb", zip_path)


def test_unextracted_zip_is_reported_with_the_fix(tmp_path: Path) -> None:
    zip_path = tmp_path / "hecks.duckdb.zip"
    zip_path.write_bytes(b"PK\x03\x04 real zip bytes")
    with pytest.raises(DatabaseNotReadyError, match="unzip"):
        check_database(tmp_path / "hecks.duckdb", zip_path)


def test_render_steps_joins_chunks_and_escapes_html() -> None:
    html = render_steps(
        [
            {"type": "ITERATION_START", "data": {"iteration": 1}},
            {"type": "THINKING_CHUNK", "data": {"chunk": "look at "}},
            {"type": "THINKING_CHUNK", "data": {"chunk": "<tables>"}},
            {"type": "THINKING_END", "data": {}},
            {
                "type": "TOOL_CALL_PARSED",
                "data": {"name": "submit_answer", "arguments": {"query": "SELECT 1"}},
            },
            {"type": "TOOL_EXECUTION_END", "data": {"name": "submit_answer", "result": "ok"}},
        ]
    )
    assert "Step 1" in html
    assert "look at &lt;tables&gt;" in html
    assert "Tool call: submit_answer" in html
    assert "query: SELECT 1" in html


def test_build_report_writes_one_page_per_run(tmp_path: Path) -> None:
    split_dir = tmp_path / "evals_hard"
    split_dir.mkdir()
    (split_dir / "a.json").write_text(
        '{"trace_id": "a", "timestamp": "2026-01-01", "duration_seconds": 1.5,'
        ' "case": {"prompt": "How many?", "gold_query": "SELECT 1"}, "events": [],'
        ' "result": {"passed": false, "submitted_query": null, "error": "No answer submitted"}}'
    )
    report = build_report(tmp_path)
    page = report.read_text()
    assert report.name == "traces.html"
    assert "How many?" in page and "No answer submitted" in page and "0 of 1 passed" in page
