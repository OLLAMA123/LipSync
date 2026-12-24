# Better lip reading: footage tips and troubleshooting

## Pick footage that can be read

| | Works | Struggles |
| --- | --- | --- |
| Mouth width | 30 px or more | under 18 px, marked "poor" |
| Angle | facing the camera, up to 45° | full profile, where the face is often lost |
| Frame rate | 24 fps or more | 15 fps and below, screen recordings that skip |
| Light and focus | even light, sharp | dark, blurred, heavy compression |
| Speech | full sentences | single words, names, shouting |
| Language | English | other languages have no network yet, only your AI model |

**Use the best copy you have.** A clip re-uploaded a few times has lost the detail that separates one word from another. Do not run it through an AI upscaler first: it invents lip shapes that were never there.

## Get more words right

- **Say what you know.** "This is the bench of a basketball game, he is talking to his coach" helps the model choose between look-alikes.
- **Give it names.** The networks rarely know names, so the model has to supply them.
- **Ask for the alternatives.** "What else could B4 be?" makes the model write and score more guesses.
- **Zoom in on time.** "Look at A from 3.2 to 4.1 in high detail" costs little and often settles one word.
- **Trim to the part that matters.** Give a start time and a length instead of a whole match.

## Troubleshooting

| You see | Why | Do this |
| --- | --- | --- |
| `Working on job ... Call lipread again` | Normal for longer clips. | Nothing. Your AI repeats the call and it continues. |
| `No faces found` | Faces too small, dark or side-on. | Pick a closer shot. |
| No turn for somebody who is talking | Their face is lost or the mouth barely moves. | Ask for a range by hand: "look at B from 4 to 6 seconds". |
| Turns with no words | The networks are not installed. | Install with `[reader]`, then `lipreading-mcp setup`. |
| `MediaPipe needs the system GL libraries` | Linux without a desktop. | `sudo apt-get install -y libegl1 libgles2` |
| `The site wants a signed-in visitor` | YouTube and others often refuse cloud servers and VPNs. | Download the video yourself and give the file. |
| `Could not download that link` | The site changed, or the video is gone. | `uv tool upgrade lipreading-mcp`, or give the file. |
| `the host returned a web page instead of the weights` | The second network's host is busy. | Try later. The first network works without it. |
| The app says the server did not start | It cannot find the command. | `lipreading-mcp install` prints the full path to use. |
| The wrong person has the bubble | Letters change after a cut. | "C is A again" is enough. |
| A sentence for somebody whose mouth is hidden | A hand, cup or microphone covers it, and the lips are guessed. | "Leave out F3, their mouth is covered." |
| The app says the server stopped | Not enough memory. It uses up to 3 GB while reading. | Close other programs, or set `LIPREADING_READERS=a` to use one network. |
| It is slow | Two networks on a CPU. | Set `LIPREADING_READERS=a` to use one, or a GPU. |

`lipreading-mcp doctor` checks ffmpeg, face tracking and the networks in one go. If that does not help, [open an issue](https://github.com/OLLAMA123/LipSync/issues/new/choose) and paste its output.

## Style the result

Ask in plain words, or name the option:

| Say | Option |
| --- | --- |
| "comic style" | `theme`: `clean`, `glass`, `neon`, `comic`, `caption` |
| "call them Sam and Alex" | `names` |
| "highlight everyone's lips" | `lips`: `speaking`, `all`, `off` |
| "subtitles too" | `also`: `srt`, `vtt`, `json`, `txt`, `gif` |
| "show me one frame first" | `preview_at` |
| "without the note in the corner" | `label` |
