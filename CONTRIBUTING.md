# Contributing

Use Python 3.12 and `uv`. Add a failing pytest before each production Python
behavior, then implement the smallest change that passes it. Run:

```bash
uv sync --locked --all-groups
uv run ruff check .
uv run mypy
uv run pytest
```

Keep examples sanitized and do not add vendor code or live infrastructure
configuration.
