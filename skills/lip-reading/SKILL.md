---
name: lip-reading
description: Read lips in a video and return an edited video with highlighted lips and speech bubbles. Use when someone asks what a person in a silent, muted or crowd video is saying, wants a clip lip-read, or wants speech bubbles or captions above people's heads.
---

# Lip-read a video

Use the `lipreading` MCP tools.

If they are missing, the server is not installed. Show the user these commands, run them once they agree, then ask for a restart of the client:

    uv tool install "lipreading-mcp[reader] @ git+https://github.com/OLLAMA123/LipSync"
    lipreading-mcp setup      # lip-reading networks, 2.2 GB, once
    lipreading-mcp doctor     # says what is still missing

1. `lipread(video)`. If it answers "Working", call it again with the same arguments.
2. Look at the labelled frame. Note the setting, who faces whom, and which letters are the same person after a cut.
3. Work through the turns in order.
   - The % on a draft is how far the networks agree: 85%+ is mostly right, under 55% mostly wrong. `{think|thing}` is a split word, `/` starts another full reading.
   - A wrong draft is usually a look-alike of the truth ("it's silly" for "listen, Celia"). Repair it from context.
   - For every split word, and every turn under 85% or without a draft, call `look(job, turns)`. Use `detail="high"` on a short range such as `A@3.2-4.1` for a single stubborn word.
   - Read the shapes before you think of words: closures (cyan bar) are p, b or m. Lip under teeth is f or v. Rounded is w, oo, oh or r.
4. Write at least three different full sentences per doubtful turn, then `score(job, guesses)`. Replace the draft only if your sentence wins by 3 or more, or the scene rules the draft out. Otherwise keep the draft, with [brackets] around the shaky words. A draft at 55% or more usually holds some right words, so do not leave it out just because it reads oddly.
5. `render(job, text, preview_at=...)` once to check the look, then `render(job, text)`.
6. Give the file path and the transcript. Say plainly which words are uncertain.

Never fill a gap with something plausible. Leave out turns that are only a smile, a yawn or chewing. Lip reading is a best guess even when it goes well, so do not present it as proof that somebody said something.
