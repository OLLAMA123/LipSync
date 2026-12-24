<!-- mcp-name: io.github.OLLAMA123/lipreading-mcp -->
<div align="center">

# LipSync: AI lip reading MCP server

**Give Claude, Codex or any AI agent a silent video. Get it back with the lips highlighted and speech bubbles showing what people are saying.**

<img src="demo/hero.webp" alt="AI lip reading demo on a silent film clip: glowing lip outlines and speech bubbles, with words like 'I just want to be awesome in space' and 'You broke my heart' read from the lips" width="880">

<sub><b>Real output.</b> No audio, no subtitles, no corrections: one command read these words from silent pixels. <a href="demo/hero.mp4">Watch in HD</a></sub>

[![License: MIT](https://img.shields.io/badge/license-MIT-3DFF88)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-4CC9FF)](pyproject.toml)
[![MCP server](https://img.shields.io/badge/MCP-server-B79CFF)](https://modelcontextprotocol.io)
![Runs locally](https://img.shields.io/badge/video_processing-local-FFB84C)

[Install](#install) · [Demos](#demos) · [How it works](#how-it-works) · [Accuracy](#how-accurate-is-ai-lip-reading) · [Guides](#guides) · [FAQ](#faq)

</div>

You have seen the clips: a muted crowd shot, a couple arguing courtside, and an AI that writes what they are saying above their heads. This is that, as an open-source [MCP](https://modelcontextprotocol.io) server. Your AI model reads the lips. LipSync finds every face, hands the model exactly the pixels it needs, checks its guesses against the footage, and renders the finished video.

```text
> read the lips in game-clip.mp4 and give me the video with speech bubbles
```

- **Finds who is talking and when.** Several people, scene cuts, faces that turn away and come back.
- **Cheap to read.** A sentence costs about 300 image tokens, not 67,000.
- **Two kinds of reader.** Up to four open-source lip-reading networks draft and vote, word by word. Your model judges, using context they do not have.
- **Asks before it reads.** Quick or thorough? Who is talking, about what, any names? One question at the start, and the names you give are listened for.
- **Tells you when it is guessing.** Every line gets an agreement score, and in our test that score tracked the truth: [77% of the words were right on lines at 70% and up, 10% on lines under 55%](#how-accurate-is-ai-lip-reading).
- **Looks finished.** Glowing lip outlines, bubbles that follow heads and dodge faces, words that light up as they are spoken, five themes.
- **Works everywhere MCP does.** Claude Code, Codex, Claude Desktop, Cursor, Gemini CLI, VS Code, Windsurf.

## Install

### Let your AI do it

Paste this into Claude Code, Codex, Cursor or any agent that can run commands:

```text
Install the LipSync AI lip reading MCP server for me: https://github.com/OLLAMA123/LipSync

1. Check that `uv` is installed. If it is not, install it the official way for my system.
2. Run: uv tool install "lipreading-mcp[reader] @ git+https://github.com/OLLAMA123/LipSync"
   On Linux without an NVIDIA GPU, add --torch-backend cpu to save several GB.
3. Run: lipreading-mcp setup
   It downloads 3.4 GB of lip-reading networks, once. Let it finish.
4. Run: lipreading-mcp doctor
   Fix anything it reports as missing.
5. Connect the app we are in: lipreading-mcp install claude
   (or codex, cursor, gemini, vscode, windsurf, claude-desktop)
6. Tell me to restart the app and then try:
   "Lip-read my-video.mp4 and give me the video with speech bubbles."

Tell me what each command does before you run it, and change nothing else on my computer.
```

### Do it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). ffmpeg is bundled if you do not have it.

```bash
uv tool install "lipreading-mcp[reader] @ git+https://github.com/OLLAMA123/LipSync"
```

```bash
lipreading-mcp setup
```

`setup` downloads two lip-reading networks (3.4 GB, once). They show up as about 5 GB of memory while reading, 8 GB with all four, but most of that is the weight files, which your system can drop when it needs the space. Two more are optional, for more opinions on hard lines (3 GB): `lipreading-mcp setup --networks 4`, or just say "thorough" when your AI asks. Then connect your client:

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
<summary><b>Claude Code plugin</b> (adds a skill that teaches Claude the workflow)</summary>

Use this instead of `lipreading-mcp install claude`, after the two commands above:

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

It answers with one question, such as "Quick or thorough? And who is talking, about what?" Say what you know: "Thorough. Two coaches after a game, one is called Rick." To skip the question, put that in your request.

No agent? With the networks installed, one command does it all:

```bash
lipreading-mcp run clip.mp4 --expect Rick overtime --theme neon --also srt
```

## Demos

**Read by AI from silent video, nothing corrected:**

| Actually said | Read from the lips | Agreement |
| --- | --- | ---: |
| ...and I just want to be awesome in space. | I just want to be awesome in space | 100% |
| You broke my heart. | You broke my heart | 100% |
| We have to follow our passions. | We have to follow our passion | 98% |
| You forgot me on earth. | You forgot me on earth | 87% |
| Why don't you just admit that you're... | Why don't you just admit that your | 73% |
| ...you have your robotics, and I just want to be awesome in space. | Robotics and I just want to be awesome especially | 71% |
| Look, Celia. | Garcia | 42%, left out |

Read by version 0.1, with its two networks. Watch: [**highlights**](demo/hero.mp4) · [**two people, wide shot**](demo/bridge.mp4), with a miss in it · [**close-up in neon**](demo/close.mp4). We picked the scenes, not the words. [All the numbers are below](#how-accurate-is-ai-lip-reading).

**Five themes:**

<img src="demo/themes.jpg" alt="Five speech bubble themes for lip-read video: clean, glass, neon, comic and caption" width="880">

Also in [comic with three people](demo/trio.mp4) and [glass with a name tag](demo/listen.mp4). These two clips and the picture show the design, so their words are the film's own subtitles.

<sub>Footage: <a href="https://mango.blender.org">Tears of Steel</a>, (CC) Blender Foundation, <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>, trimmed and drawn on.</sub>

## How it works

```mermaid
flowchart LR
    Q[One question:<br/>how thorough,<br/>what do you know?] --> V[Video or link] --> T[Track faces<br/>and lips]
    T --> S[Find who<br/>speaks when]
    S --> N[2 to 4 local networks<br/>draft and vote]
    S --> L[Lip strips]
    N --> M((Your AI model<br/>reads and judges))
    L --> M
    M <--> C[Score guesses<br/>against the lips]
    M --> R[Render bubbles<br/>and lip glow]
```

A frontier model looking at whole frames is a poor lip reader: the mouth is a few dozen pixels in a two-megapixel image. LipSync crops the mouth from the **original pixels**, levels it, and packs the frames where the lips actually move into one strip. This is what the model sees for "We have to follow our passions":

<img src="demo/lip-strip.jpg" alt="Lip strip: 25 timestamped mouth crops from one sentence, with cyan bars marking where the lips touch" width="560">

```text
2.33.  2.50M  2.75A  2.96M  3.00.  3.21M  3.25.  3.33A  3.50M  3.58A  3.71M  3.87A  4.04.
```

The networks drafted this line as "we have to follow our passion", at 98% agreement. Yellow is the time. A cyan bar means the lips measurably touched, which narrows that sound to p, b or m. The line under it is the same thing as text: `M` shut, `F` lip under teeth, `O` rounded, `A` open, `E` spread.

### Token cost

| What the model receives | Image tokens on Claude |
| --- | ---: |
| Those 25 frames as full 1080p images | 67,275 |
| **The same 25 frames as a lip strip** | **300** |
| A labelled frame of the scene | 336 to 448 |
| Tool definitions and instructions, once | about 1,700 (text) |

Sheets are cut to whole 28 px patches, and near-identical frames are skipped.

### Tools

| Tool | What it does |
| --- | --- |
| `lipread` | Has your model ask you first, then tracks everyone, finds the speaking turns and drafts the words with 1 to 4 networks. Takes a file or a link. |
| `look` | Lip strips for any turn or time range, at three detail levels. |
| `score` | Ranks the model's guesses, next to the networks' own draft, by how well they explain the lips. |
| `render` | The finished `.mp4`, `.mov` or `.gif`, a still preview, and `.srt`, `.vtt`, `.json` or `.txt`. |

Slow work does not hit client timeouts: a call returns within 45 seconds and picks up where it was when repeated, and finished analysis is cached. One job covers up to 3 minutes of video, so longer ones are read in pieces.

## How accurate is AI lip reading?

Good on clear speech, poor on hard shots, and this tool tells you which one you are looking at.

We ran the two quick networks on the first seven minutes of *Tears of Steel* without sound and compared them with the film's subtitles: 38 speaking turns, 203 words, with fast cuts, turned heads and mouths as small as 17 px. They got **46% of the words** right overall. What matters more is that the agreement score knew which ones:

| Agreement | Words read | Right |
| --- | ---: | ---: |
| **85% and up** | 46 | **76%** |
| **70 to 85%** | 47 | **79%** |
| 55 to 70% | 35 | 51% |
| under 55% | 29 | 10% |

So you can mostly trust lines at 70% and up, the lowest are left out of automatic output, and your AI model spends its effort on the middle. All four networks together got 45%, so [they add choices for your AI rather than more right words](docs/accuracy.md#two-networks-or-four). This is the networks alone. In a first small test with a model on top, Claude Sonnet 5.6 did [not beat them](docs/accuracy.md#with-an-ai-model-on-top), so treat its rewrites as guesses too.

**[See all 38 lines, misses included](docs/accuracy.md)**, or run the same test on your own footage.

Models cannot do this alone yet. In a [separate blind test](https://x.com/altryne/status/2133065738084876742) on a muted podcast clip, GPT-6.3 Astra got 8.2% of the words by itself, and 71.7% once four open lip-reading networks were merged with context. That used other software, but it is the recipe LipSync follows.

**What helps:** a mouth at least 30 px wide, a face turned less than 45°, good light, 24 fps or more, English.

**What no lip reader can do:** tell *pat* from *bat* from *mat*. They look identical. Only context separates them, so shaky words get a dotted underline, bubbles that are mostly a guess carry a "?", and every video carries a small "AI lip-read" note unless you turn it off.

## Guides

- [**Set up each app**](docs/clients.md): Claude Code, Codex, Cursor, Claude Desktop, Gemini CLI, VS Code, Windsurf, HTTP
- [**How AI lip reading works**](docs/how-it-works.md): every step, which sounds look the same, and what it costs in tokens
- [**Accuracy, line by line**](docs/accuracy.md): everything it read in the test, misses included, and how to test your own footage
- [**Better results and troubleshooting**](docs/tips.md): which footage works, how to steer the model, common errors

## Settings

| Variable | Default | |
| --- | --- | --- |
| `LIPREADING_READERS` | you are asked | Fixes the networks, so nobody asks about them: `1` is fastest, `2` quick, `4` thorough, `off` none. |
| `LIPREADING_CACHE` | `~/.cache/lipreading-mcp` | Models, downloads and finished analysis |
| `LIPREADING_WAIT` | `45` | Seconds before a long call hands back control |

## FAQ

**How do I find out what someone is saying in a video with no sound?**
Install LipSync, then ask your AI to lip-read the file. You get a transcript, a confidence for every line, and the video with speech bubbles. It works best when the face is turned to the camera and the mouth is at least 30 px wide.

**Can Claude or ChatGPT read lips from a video?**
Not well on their own. They can with the right input, and this server provides it: tracked, cropped, timed mouth images, network drafts and a way to test guesses.

**Does it work on silent or muted video?**
Yes, that is what it is for. Audio is never used for reading. If the source has sound, it is kept in the output.

**Does my video get uploaded?**
Tracking, the networks and rendering run on your machine. The small lip strips and labelled frames go to whichever AI model you are using.

**Do I need a GPU?**
No. A 20-second clip took about 90 seconds from start to finish on a 4-core CPU with the two quick networks, and about 3 minutes with all four. CUDA and Apple Silicon are used for the networks if present.

**Why does it ask me something first?**
Many sounds look the same on the lips, so "it is about a basketball game and one of them is called Rick" settles words that the pixels cannot. Put it in your request and nothing is asked.

**Can I add more lip-reading networks?**
Yes. Two come with `setup`. Say "thorough" or run `lipreading-mcp setup --networks 4` for all four. [What each one adds](docs/accuracy.md#two-networks-or-four) is measured.

**Is it free?**
Yes, the code is MIT licensed and everything except your AI model runs on your computer. `lipreading-mcp run` works without any AI subscription.

**Which languages?**
The networks are English only. Your model can still read other languages from the strips, with lower accuracy.

**Is this a lip-sync or dubbing tool?**
No, the opposite. Lip-sync tools move a mouth to match audio. This lip reader works out the words from the mouth (visual speech recognition, or VSR) and changes nobody's face.

**Can I correct the words?**
Tell your agent what to change and render again. The analysis is cached, so only the rendering is redone.

## Use it fairly

A lip-read line is a guess. Do not present it as proof that somebody said something, and do not use it to listen in on people who expect privacy. Use footage you have the right to use.

## Credits

[Auto-AVSR](https://github.com/mpc001/auto_avsr) (code Apache-2.0) and [BRAVEn and RAVEn](https://github.com/ahaliassos/raven) (MIT) networks. Pretrained weights may carry terms from the data they were trained on, so check before commercial use · [MediaPipe](https://github.com/google-ai-edge/mediapipe) face landmarks · [chaplin](https://github.com/amanvirparhar/chaplin) for hosting weights · [silent-read](https://github.com/hoodiefade/silent-read) and [blind-lip-reading](https://github.com/AKCodez/blind-lip-reading) for showing the merge approach works · Inter and Comic Neue fonts. Details in [NOTICE](NOTICE).

Want to help? See [CONTRIBUTING.md](CONTRIBUTING.md). What changed: [CHANGELOG.md](CHANGELOG.md). MIT licensed. If this made you laugh or saved you time, a ⭐ helps other people find it.
