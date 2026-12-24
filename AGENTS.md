# Working on this repository

An MCP server that lets a vision model read lips in video and renders the result.

    uv sync --extra reader --group dev      # or: pip install -e '.[reader]' pytest ruff
    uv run pytest -q
    uv run ruff check . && uv run ruff format --check .

| File | Job |
| --- | --- |
| `media.py` | ffmpeg in and out, link downloads, cache folder |
| `faces.py` | detect and track faces, 478 landmarks each, cuts |
| `lips.py` | landmarks to mouth shapes and speaking turns |
| `strips.py` | the images the model reads, sized to token patches |
| `fit.py` | text to mouth shapes, guess scoring without a network |
| `readers/` | the optional networks: `panel.py` crops, downloads, votes; `net.py` models; `decode.py` search, scores, alignment |
| `merge.py` | word-by-word voting |
| `render.py` | lip glow, bubbles, themes, subtitles |
| `jobs.py` | background work, caching, turns and text to video |
| `server.py` | the four MCP tools |
| `cli.py` | command line and client registration |

Things to keep true:

- stdout belongs to the MCP protocol. Never print from library code.
- Import torch lazily. Codex allows 10 s for startup.
- A tool call returns within `LIPREADING_WAIT` seconds (45). Long work resumes on the next identical call.
- Tool descriptions and results are paid for in tokens on every use. Keep them short.
- Landmarks and crops come from original pixels. Do not upscale with a generative model: it invents lip shapes.
- To use the server rather than work on it, read `skills/lip-reading/SKILL.md`.
