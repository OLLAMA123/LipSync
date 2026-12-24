# Changelog

## 0.2.0

- Four networks instead of two, if you want them: BRAVEn and RAVEn join the two Auto-AVSR ones. The quick pair is now Auto-AVSR and BRAVEn, because they make different mistakes.
- The server has your AI ask you one question before it reads: quick or thorough, and what you know about the scene.
- `expect`: names and unusual words to listen for.
- A line now also shows a network's own sentence when it has words the vote left out, so that your AI can pick the one that fits.
- Adding networks later only runs the new ones.
- `lipreading-mcp setup --networks 4` and `run --networks 4 --expect ...` replace `setup --readers`.
- Clearer messages when a download is refused, and a failure is no longer retried on every call.

## 0.1.0

First release.

- Four MCP tools: `lipread`, `look`, `score`, `render`.
- Face tracking for several people, across cuts, with speaking turns.
- Two Auto-AVSR networks that draft and vote, with an agreement score per line.
- Speech bubbles in five themes, glowing lips, word-by-word timing, and mp4, mov, gif, srt, vtt, json and txt output.
- One-command setup for Claude Code, Codex, Claude Desktop, Cursor, Gemini CLI, VS Code and Windsurf.
- `benchmarks/subtitles.py` to measure accuracy on any subtitled video.
