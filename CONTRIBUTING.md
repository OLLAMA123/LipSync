# Contributing

Bug reports, misread clips and pull requests are welcome.

**The most useful thing you can send** is a clip it got wrong, together with what was really said. Use the "It misread a clip" issue form, and only share footage you have the right to share.

## Code

```bash
uv sync --extra reader --group dev
```

```bash
uv run pytest -q
```

```bash
uv run ruff check . && uv run ruff format --check .
```

[AGENTS.md](AGENTS.md) explains the layout and the rules that keep the server fast and cheap to use. It works for people and for coding agents.

If you change how lips are read, measure it with [`benchmarks/subtitles.py`](benchmarks/subtitles.py) before and after, and put both tables in the pull request.

## Ideas worth building

- Networks for other languages.
- Tracking faces in full profile.
- A measured comparison of what different AI models add on top of the drafts.
