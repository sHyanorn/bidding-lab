# CLAUDE.md

This repository trains CTCVR models on the Criteo Attribution dataset, turns their predictions into bids, and replays the bids on logged auctions with and without daily campaign budgets and pacing. Its results are fixed in advance by a registration, so the order of work and what is read when matter as much as the code.

## Read before starting

1. `docs/PREREGISTRATION.md`: questions, labels, stop conditions and what is read when. Nothing here overrides it; a change to it is an amendment in `docs/AMENDMENTS.md`
2. `docs/METHODS.md`: every formula and setting the code implements; code must match it
3. `docs/DECISIONS.md`: decisions already made and their reasons
4. `docs/TASKS.md`: start from the first unchecked item
5. `docs/DATA.md`: the file, its terms and where it lives

## Conventions

- One commit per task, Conventional Commits in English, with a short subject that says what changed and why
- Check off tasks when done; append new decisions to DECISIONS.md
- If code and METHODS.md differ, METHODS.md is changed first, as an amendment once the registration is committed
- Everything committed (code, comments, docs, commit messages) is in English and concise

## Common commands

```bash
uv sync --locked
uv run pytest -q
uv run ruff check . && uv run ruff format --check . && uv run mypy
go test -race -timeout 30m ./...
golangci-lint run
test -z "$(gofmt -l .)" && go vet ./...
```

## Hard rules

- Never commit data, predictions, model files, logs with row-level values, or any file derived row by row from the data. Aggregate results and records only
- Reads follow PREREGISTRATION 4: before the registration, only the per-day counts; the test file (days 22 to 28) is opened only by the whole-file checks that write it, the anchor read and the main read, each read through its committed read entry
- Selection reads only the committed trial records; no model, configuration or pacer is chosen by a test-day number
- Fix the seed of every random process; torch fits and predictions run on 4 threads with deterministic algorithms
- No test reads the real data; CI uses synthetic data only
- The Go replay and the Python reference replay must agree on validation days before the main read
- Python functions are typed and pass mypy in strict mode; Go code passes golangci-lint
