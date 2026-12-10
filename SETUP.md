# Setup

Please finish these steps before your interview so that the whole session goes to the
exercise. They take about ten minutes, most of it download time. You need macOS or Linux,
about 1.5 GB of free disk space, and a terminal.

If a step fails, email your recruiter with the error message. We would rather fix it
before the call than during it.

## 1. Install Git LFS and uv

The database ships through Git LFS, and the project uses `uv` to manage Python and its
dependencies.

```bash
brew install git-lfs uv
```

```bash
git lfs install
```

Without Homebrew, follow the instructions at https://git-lfs.com and
https://docs.astral.sh/uv/getting-started/installation/. You do not need to install
Python yourself. `uv` downloads Python 3.13 if you do not have it.

## 2. Clone the repository and extract the database

```bash
git clone https://github.com/hex-inc/ai-eng-takehome.git
```

```bash
cd ai-eng-takehome
```

```bash
unzip hecks.duckdb.zip
```

This extracts `hecks.duckdb` (about 645 MB) into the repository root.

If `unzip` says the file is not a zip archive, Git LFS was not installed when you
cloned, and the file is a small pointer to the real archive. Run `git lfs install` and
`git lfs pull`, then run `unzip hecks.duckdb.zip` again.

## 3. Install the dependencies

```bash
uv sync
```

## 4. Add your OpenRouter API key

Your recruiter or interviewer sends you an OpenRouter API key. Put it in a file named
`.env` in the repository root:

```bash
cp .env.example .env
```

Then open `.env` and paste the key after `OPENROUTER_API_KEY=`. Git ignores this file.

The key is only for the agent in this repository. You do not need to add it to your
editor or to your own coding assistant.

If the key has not arrived yet, finish the other steps. You can add the key when the
interview starts.

## 5. Check that everything works

```bash
uv run check-setup
```

You should see two `OK` lines: one for the database and one for the API key. If a line
says `FAIL`, it tells you which command to run.

## 6. Optional: try it

```bash
uv run interactive
```

```bash
uv run evaluate --limit 5
```

The first command starts a chat with the agent. The second runs five eval cases and
prints a link to a page that shows each step the agent took.

You are welcome to read the README and look around the code before the interview. Use
whatever editor and AI coding tools you normally work with.
