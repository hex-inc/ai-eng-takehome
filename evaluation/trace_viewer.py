#!/usr/bin/env python3
"""Turn the JSON traces from an eval run into one HTML page you can read.

Each eval run saves one JSON trace per case under logs/run_<timestamp>/<split>/.
This module renders those traces as logs/run_<timestamp>/traces.html. The page shows
what the trace files already contain: the question, the gold and submitted queries,
the result, and each step the agent took (thinking, responses, tool calls and tool
results). It does not add any analysis of its own.

`uv run evaluate` writes the page at the end of every run. To rebuild it by hand:

    uv run traces                      # most recent run under logs/
    uv run traces logs/run_20260101_120000
    uv run traces --open               # also open the page in your browser
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from html import escape
from pathlib import Path
from typing import Any

REPORT_NAME = "traces.html"

_CSS = """
:root {
  --bg: #ffffff; --fg: #1f2328; --muted: #656d76; --border: #d0d7de;
  --panel: #f6f8fa; --pass: #1a7f37; --fail: #cf222e; --tool: #9a6700;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117; --fg: #e6edf3; --muted: #8d96a0; --border: #30363d;
    --panel: #161b22; --pass: #3fb950; --fail: #f85149; --tool: #d29922;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0 auto; padding: 24px 16px 64px; max-width: 980px; background: var(--bg);
  color: var(--fg); font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 32px 0 8px; }
.sub { color: var(--muted); margin: 0 0 8px; }
details.case { border: 1px solid var(--border); border-radius: 6px; margin: 8px 0; }
details.case > summary {
  cursor: pointer; padding: 10px 12px; display: flex; gap: 10px; align-items: baseline;
}
details.case[open] > summary { border-bottom: 1px solid var(--border); }
.badge { font-weight: 600; font-size: 12px; flex: none; width: 38px; }
.badge.pass { color: var(--pass); }
.badge.fail { color: var(--fail); }
.num { color: var(--muted); flex: none; font-variant-numeric: tabular-nums; }
.body { padding: 4px 12px 12px; }
.label {
  font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
  color: var(--muted); margin: 14px 0 4px;
}
.label.tool { color: var(--tool); }
.label.error { color: var(--fail); }
pre {
  margin: 0; padding: 10px 12px; background: var(--panel); border: 1px solid var(--border);
  border-radius: 6px; white-space: pre-wrap; overflow-wrap: anywhere;
  font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace;
  max-height: 420px; overflow: auto;
}
pre.thinking { color: var(--muted); font-style: italic; }
.step {
  margin: 20px 0 0; padding-top: 12px; border-top: 1px dashed var(--border);
  font-weight: 600;
}
.meta { color: var(--muted); font-size: 13px; margin: 8px 0 0; }
"""


def _block(label: str, text: str, *, label_class: str = "", pre_class: str = "") -> str:
    """Render a labelled block of preformatted text."""
    label_attr = f"label {label_class}".strip()
    pre_attr = f' class="{pre_class}"' if pre_class else ""
    return (
        f'<div class="{label_attr}">{escape(label)}</div>'
        f"<pre{pre_attr}>{escape(text)}</pre>"
    )


def _format_arguments(arguments: Any) -> str:
    """Format tool call arguments, keeping multi-line strings readable."""
    if not isinstance(arguments, dict):
        return json.dumps(arguments, indent=2, default=str)
    parts: list[str] = []
    for key, value in arguments.items():
        text = value if isinstance(value, str) else json.dumps(value, indent=2, default=str)
        parts.append(f"{key}:\n{text}" if "\n" in text else f"{key}: {text}")
    return "\n\n".join(parts) or "(no arguments)"


def render_steps(events: list[dict[str, Any]]) -> str:
    """Render the agent's events as HTML, in the order they happened.

    Streaming chunks are joined back into whole thinking and response blocks.
    """
    out: list[str] = []
    thinking: list[str] = []
    response: list[str] = []

    def flush_thinking() -> None:
        text = "".join(thinking).strip()
        if text:
            out.append(_block("Thinking", text, pre_class="thinking"))
        thinking.clear()

    def flush_response() -> None:
        text = "".join(response).strip()
        if text:
            out.append(_block("Response", text))
        response.clear()

    for event in events:
        kind = event.get("type")
        data = event.get("data") or {}
        if kind == "ITERATION_START":
            flush_thinking()
            flush_response()
            out.append(f'<div class="step">Step {escape(str(data.get("iteration", "?")))}</div>')
        elif kind == "THINKING_CHUNK":
            thinking.append(str(data.get("chunk", "")))
        elif kind == "THINKING_END":
            flush_thinking()
        elif kind == "RESPONSE_CHUNK":
            flush_thinking()
            response.append(str(data.get("chunk", "")))
        elif kind == "GENERATION_END":
            flush_thinking()
            flush_response()
        elif kind == "TOOL_CALL_PARSED":
            out.append(
                _block(
                    f"Tool call: {data.get('name', 'unknown')}",
                    _format_arguments(data.get("arguments", {})),
                    label_class="tool",
                )
            )
        elif kind == "TOOL_EXECUTION_END":
            out.append(
                _block(
                    f"Tool result: {data.get('name', 'unknown')}",
                    str(data.get("result", "")),
                    label_class="tool",
                )
            )
        elif kind == "AGENT_ERROR":
            out.append(
                _block("Agent error", str(data.get("error", "Unknown")), label_class="error")
            )

    flush_thinking()
    flush_response()
    return "".join(out) or '<p class="meta">The trace has no agent steps.</p>'


def render_case(number: int, trace: dict[str, Any]) -> str:
    """Render one trace as a collapsible section."""
    case = trace.get("case") or {}
    result = trace.get("result") or {}
    passed = bool(result.get("passed"))
    badge_class, badge_text = ("pass", "PASS") if passed else ("fail", "FAIL")
    badge = f'<span class="badge {badge_class}">{badge_text}</span>'

    body: list[str] = [_block("Question", str(case.get("prompt", "")))]
    body.append(_block("Gold query", str(case.get("gold_query", ""))))
    body.append(_block("Submitted query", str(result.get("submitted_query") or "(none)")))
    if result.get("error"):
        body.append(_block("Result", str(result["error"]), label_class="error"))

    meta: list[str] = []
    duration = trace.get("duration_seconds")
    if isinstance(duration, int | float):
        meta.append(f"{duration:.1f}s")
    if trace.get("trace_id"):
        meta.append(f"{trace['trace_id']}.json")
    if meta:
        body.append(f'<p class="meta">{escape(" · ".join(meta))}</p>')

    body.append(render_steps(trace.get("events") or []))

    return (
        '<details class="case"><summary>'
        f'{badge}<span class="num">{number}</span>'
        f"<span>{escape(str(case.get('prompt', '')))}</span>"
        f'</summary><div class="body">{"".join(body)}</div></details>'
    )


def load_traces(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load every trace in a run directory, grouped by split and ordered by time."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(run_dir.rglob("*.json")):
        try:
            trace = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(trace, dict) or "events" not in trace:
            continue
        split = path.parent.name if path.parent != run_dir else run_dir.name
        groups.setdefault(split, []).append(trace)
    for traces in groups.values():
        traces.sort(key=lambda t: str(t.get("timestamp", "")))
    return groups


def build_report(run_dir: Path) -> Path:
    """Write traces.html for a run directory and return its path."""
    groups = load_traces(run_dir)
    sections: list[str] = []
    for split, traces in groups.items():
        passed = sum(1 for t in traces if (t.get("result") or {}).get("passed"))
        sections.append(f"<h2>{escape(split)}</h2>")
        sections.append(f'<p class="sub">{passed} of {len(traces)} passed</p>')
        sections.extend(render_case(i, t) for i, t in enumerate(traces, start=1))
    if not sections:
        sections.append('<p class="sub">This run has no traces.</p>')

    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Traces: {escape(run_dir.name)}</title><style>{_CSS}</style></head><body>"
        f"<h1>Agent traces</h1><p class=\"sub\">{escape(run_dir.name)}. "
        "Click a case to see each step the agent took.</p>"
        f"{''.join(sections)}</body></html>"
    )
    report = run_dir / REPORT_NAME
    report.write_text(page)
    return report


def latest_run_dir(logs_dir: Path = Path("logs")) -> Path | None:
    """Return the most recent run directory under logs/, if there is one."""
    runs = sorted(p for p in logs_dir.glob("run_*") if p.is_dir())
    return runs[-1] if runs else None


def main() -> None:
    """Build traces.html for a run directory."""
    parser = argparse.ArgumentParser(description="Render eval traces as an HTML page")
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help="Run directory, such as logs/run_20260101_120000 (default: the most recent run)",
    )
    parser.add_argument("--open", action="store_true", help="Open the page in your browser")
    args = parser.parse_args()

    run_dir = args.run_dir or latest_run_dir()
    if run_dir is None or not run_dir.is_dir():
        print("No run directory found. Run `uv run evaluate` first.", file=sys.stderr)
        sys.exit(1)

    report = build_report(run_dir)
    print(f"Wrote {report}")
    if args.open:
        webbrowser.open(report.resolve().as_uri())


if __name__ == "__main__":
    main()
