# Live interview brief

This is the one-hour version of the exercise. The README describes the four-hour
take-home. For the live version, this page replaces the README's "Rules" and
"Submission" sections: you do not need a write-up or a fork. Please finish
[SETUP.md](SETUP.md) before the call.

## The task

You are improving an agent that answers natural-language questions with a SQL query
over a DuckDB database (`hecks.duckdb`). The agent starts with one tool, `submit_answer`,
so it cannot look at the database or the business rules yet. Your job is to raise the
pass rate on the hard eval set as far as you can in about 45 minutes.

The hard questions depend on business rules in `evaluation/data/guides/`. The agent has
to find the right guide and apply its rules.

## Rules

- Use any AI coding tools you like. We encourage it, and we want to see how you work
  with them.
- Do not edit the guide files. In a real deployment you do not control the customer's
  documentation.
- Do not hard-code this database's schema or these questions into the agent. We score
  submissions on a held-out set, so the agent should work on warehouses and guides it
  has not seen.
- Do not change the evaluation logic to raise your score. You add tools in
  `create_tools()` in `evaluation/evaluate.py`, and in `interactive.py` if you want them
  in the REPL.
- Think out loud and ask questions. Your interviewer is there to help.

## Commands

Run a sample of the hard set while you iterate. A full run takes longer, and a sample of
twelve is enough to see whether a change helped.

```bash
uv run evaluate --limit 12 --concurrency 12
```

`--limit` samples cases from across the whole set, and the sample is the same every
time, so you can compare runs. Pass `--seed 1` for a different sample, or
`--filter airline` to run only the cases that mention a word.

Each run prints a link to `traces.html`. Open it to read each step the agent took for
every case: its thinking, its tool calls and what the tools returned.

```bash
uv run interactive
```

The REPL runs whatever SQL the agent submits and shows the result. Type `/eval 3` to ask
hard case 3 and score the answer against the gold query.

Run the full hard set when you want a real number:

```bash
uv run evaluate --concurrency 16
```

## Things to know

- The agent's answers vary between runs, so one or two cases can flip without any
  change to the code. Treat a difference of one case as noise.
- The agent runs `openai/gpt-oss-120b` through OpenRouter. You can change the model in
  `framework/llm.py`.
- `framework/database.py` has helpers that list schemas, list tables and describe
  columns. The agent does not use them yet.

## How the hour goes

| Time | What happens |
|---|---|
| 5 minutes | Introductions and any setup questions |
| 45 minutes | The exercise |
| 5 minutes | What you would try next |
| 5 minutes | Your questions for us |
