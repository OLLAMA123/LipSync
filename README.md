<!-- mcp-name: io.github.OLLAMA123/lipreading-mcp -->
<div align="center">

# LipSync: AI lip reading MCP server

**Give Claude, Codex or any AI agent a silent video. Get it back with the lips highlighted and speech bubbles showing what people are saying.**

<img src="demo/hero.webp" alt="AI lip reading demo: lips outlined in green and blue with speech bubbles above people's heads, each word lighting up as it is spoken" width="880">

[![License: MIT](https://img.shields.io/badge/license-MIT-3DFF88)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-4CC9FF)](pyproject.toml)
[![MCP server](https://img.shields.io/badge/MCP-server-B79CFF)](https://modelcontextprotocol.io)
![Runs locally](https://img.shields.io/badge/video_processing-local-FFB84C)

[Install](#install) · [Demos](#demos) · [How it works](#how-it-works) · [Accuracy](#how-accurate-is-ai-lip-reading) · [FAQ](#faq)

</div>

You have seen the clips: a muted crowd shot, a couple arguing courtside, and an AI that writes what they are saying above their heads. This is that, as an open-source [MCP](https://modelcontextprotocol.io) server. Your AI model reads the lips. LipSync finds every face, hands the model exactly the pixels it needs, checks its guesses against the footage, and renders the finished video.

```text
> read the lips in game-clip.mp4 and give me the video with speech bubbles
```

- **Finds who is talking and when.** Several people, scene cuts, faces that turn away and come back.
- **Cheap to read.** A sentence costs about 300 image tokens, not 67,000.
- **Two kinds of reader.** Your model judges. Optional open-source lip-reading networks draft and vote, word by word.
- **Checks guesses.** Every sentence is scored against the measured mouth shapes, so the model cannot just make something up that sounds nice.
- **Looks finished.** Glowing lip outlines, bubbles that follow heads and dodge faces, words that light up as they are spoken, five themes.
- **Works everywhere MCP does.** Claude Code, Codex, Claude Desktop, Cursor, Gemini CLI, VS Code, Windsurf.

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). ffmpeg is bundled if you do not have it.

```bash
uv tool install "lipreading-mcp[reader] @ git+https://github.com/OLLAMA123/LipSync"
```

```bash
lipreading-mcp setup
```

Then connect your client:

| Client | Command |
| --- | --- |
| **Claude Code** | `lipreading-mcp install claude` |
| **Codex** | `lipreading-mcp install codex` |
| **Cursor** | `lipreading-mcp install cursor` |
| **Claude Desktop** | `lipreading-mcp install claude-desktop` |
| **Gemini CLI** | `lipreading-mcp install gemini` |
| **VS Code** | `lipreading-mcp install vscode` |
| **Windsurf** | `lipreading-mcp install windsurf` |

<details>
<summary><b>Claude Code plugin</b> (server plus a lip-reading skill, one step)</summary>

```text
/plugin install lipreading --marketplace OLLAMA123/LipSync
```

</details>

<details>
<summary><b>Any other MCP client</b></summary>

```json
{
  "mcpServers": {
    "lipreading": { "command": "lipreading-mcp" }
  }
}
```

Codex, in `~/.codex/config.toml`:

```toml
[mcp_servers.lipreading]
command = "lipreading-mcp"
```

Over HTTP on your own machine: `lipreading-mcp serve --http --port 8765`, then connect to `http://127.0.0.1:8765/mcp`.

</details>

<details>
<summary><b>Lighter install, Docker, and Linux notes</b></summary>

- **Without the networks** (no PyTorch): leave out `[reader]`. Your model then reads on its own, which is much less accurate.
- **CPU-only PyTorch on Linux** saves several GB: add `--torch-backend cpu` to the `uv tool install` command.
- **Headless Linux** may need GL libraries for face tracking: `sudo apt-get install -y libegl1 libgles2`.
- **Docker:** `docker build -t lipreading-mcp .`, then use `docker run -i --rm -v "$PWD:/work" -v lipreading:/cache lipreading-mcp` as the command.
- `lipreading-mcp doctor` tells you what is missing.

</details>

## Try it

Ask your agent, in your own words:

> Lip-read `demo/input.mp4` and give me the video.

> What is the guy in the red jacket saying at 0:42? https://youtu.be/...

> Lip-read this clip in the neon theme, call them Sam and Alex, and export subtitles too.

No agent? With the networks installed, one command does it all:

```bash
lipreading-mcp run clip.mp4 --theme neon --also srt
```

## Demos

| | |
| --- | --- |
| [**Two people, wide shot**](demo/bridge.mp4) · `clean` | [**Close-up across cuts**](demo/close.mp4) · `neon` |
| [**Three people, one talking**](demo/trio.mp4) · `comic` | [**Over the shoulder, with a name**](demo/listen.mp4) · `glass` |

<img src="demo/themes.jpg" alt="Five speech bubble themes for lip-read video: clean, glass, neon, comic and caption" width="880">

<sub>Footage: <a href="https://mango.blender.org">Tears of Steel</a>, (CC) Blender Foundation, <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>, trimmed and drawn on. The words in these demos are the film's own subtitles, so they show the tracking, timing and design. They are not a claim about accuracy.</sub>

## How it works

```mermaid
flowchart LR
    V[Video or link] --> T[Track faces<br/>and lips]
    T --> S[Find who<br/>speaks when]
    S --> N[Local networks<br/>draft and vote]
    S --> L[Lip strips]
    N --> M((Your AI model<br/>reads and judges))
    L --> M
    M <--> C[Score guesses<br/>against the lips]
    M --> R[Render bubbles<br/>and lip glow]
```

A frontier model looking at whole frames is a poor lip reader: the mouth is a few dozen pixels in a two-megapixel image. LipSync crops the mouth from the **original pixels**, levels it, and packs the frames where the lips actually move into one strip. This is what the model sees for "We have to follow our passions":

<img src="demo/lip-strip.jpg" alt="Lip strip: 25 timestamped mouth crops from one sentence, with cyan bars marking where the lips touch" width="880">

```text
2.33.  2.50M  2.75A  2.96M  3.00.  3.21M  3.25.  3.33A  3.50M  3.58A  3.71M  3.87A  4.04.
```

Yellow is the time. A cyan bar means the lips measurably touched, which narrows that sound to p, b or m. The line under it is the same thing as text: `M` shut, `F` lip under teeth, `O` rounded, `A` open, `E` spread.

### Token cost

| What the model receives | Image tokens on Claude |
| --- | ---: |
| Those 25 frames as full 1080p images | 67,275 |
| **The same 25 frames as a lip strip** | **300** |
| A labelled frame of the scene | 336 to 448 |
| All four tool definitions, once | about 1,000 (text) |

Sheets are cut to whole 28 px patches, and near-identical frames are skipped.

### Tools

| Tool | What it does |
| --- | --- |
| `lipread` | Tracks everyone, finds the speaking turns, drafts the words. Takes a file or a link. |
| `look` | Lip strips for any turn or time range, at three detail levels. |
| `score` | Ranks the model's guesses by mouth-shape fit and by the networks. Lists words that look the same on the lips. |
| `render` | The finished `.mp4`, `.mov` or `.gif`, a still preview, and `.srt`, `.vtt`, `.json` or `.txt`. |

Long videos never hit client timeouts. A call returns within 45 seconds and picks up where it was when repeated, and finished analysis is cached.

## How accurate is AI lip reading?

Better than you would guess with help, and bad without it.

In a [blind test on a muted 52-second podcast clip](https://x.com/altryne/status/2133065738084876742), GPT-6.3 Astra alone got **8.2%** of the words. Four open lip-reading networks merged with context got **71.7%**. That result is why LipSync does not just show frames to a model. It follows the same recipe: original-pixel crops, several views of each mouth, networks that vote, and a language model that settles the split words from context.

That test used other software, so do not read 71.7% as this project's score.

**What helps:** a mouth at least 30 px wide, a face turned less than 45°, good light, 24 fps or more, English.

**What no lip reader can do:** tell *pat* from *bat* from *mat*. They look identical. Only context separates them, so words the reader is unsure of are marked with a dotted underline, and every video carries a small "AI lip-read" note unless you turn it off.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `LIPREADING_READERS` | `a` | `a,b` runs a second network that votes too. `off` disables them. |
| `LIPREADING_CACHE` | `~/.cache/lipreading-mcp` | Models, downloads and finished analysis |
| `LIPREADING_WAIT` | `45` | Seconds before a long call hands back control |

## FAQ

**Can Claude or ChatGPT read lips from a video?**
Not well on their own. They can with the right input, and this server provides it: tracked, cropped, timed mouth images, network drafts and a way to test guesses.

**Does it work on silent or muted video?**
Yes, that is what it is for. Audio is never used for reading. If the source has sound, it is kept in the output.

**Does my video get uploaded?**
Tracking, the networks and rendering run on your machine. The small lip strips and labelled frames go to whichever AI model you are using.

**Do I need a GPU?**
No. It uses CUDA or Apple Silicon for the networks if present. Tracking and rendering run on the CPU.

**Which languages?**
The bundled networks are English only. Your model can still read other languages from the strips, with lower accuracy.

**Is this a lip-sync or dubbing tool?**
No, the opposite. It does not change anyone's mouth. It reads what the mouth is saying (visual speech recognition) and adds speech bubbles.

**Can I correct the words?**
Tell your agent what to change and render again. The analysis is cached, so only the rendering is redone.

## Use it fairly

A lip-read line is a guess. Do not present it as proof that somebody said something, and do not use it to listen in on people who expect privacy. Use footage you have the right to use.

## Credits

[Auto-AVSR](https://github.com/mpc001/auto_avsr) networks (code Apache-2.0; the authors note that the pretrained weights may carry terms from their training data, so check before commercial use) · [MediaPipe](https://github.com/google-ai-edge/mediapipe) face landmarks · [chaplin](https://github.com/amanvirparhar/chaplin) for hosting weights · [silent-read](https://github.com/hoodiefade/silent-read) and [blind-lip-reading](https://github.com/AKCodez/blind-lip-reading) for showing the merge approach works · Inter and Comic Neue fonts. Details in [NOTICE](NOTICE).

Working on the code? See [AGENTS.md](AGENTS.md). MIT licensed. If this made you laugh or saved you time, a ⭐ helps other people find it.
