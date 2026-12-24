# How accurate is AI lip reading? Every line, misses included

Most lip-reading demos show you the hits. This page shows everything the LipSync networks read in one test, so you can judge what to expect.

## The test

The first 6 minutes 52 seconds of the short film [Tears of Steel](https://mango.blender.org), without its sound. It is a hard case: fast cuts, moving cameras, half-turned heads, dim rooms, and mouths as small as 17 pixels. Every English subtitle was compared with what the networks read from the lips of whoever was on screen at that moment.

- 55 subtitled lines or groups of lines. In 17 of them no speaker's lips could be tracked, because they were off camera, turned away or too brief.
- 38 speaking turns were read, with 203 words in them.
- **93 of 203 words were right: 46%.**

This is the quick choice, two networks, on their own. No AI model reviewed the drafts, and nothing was corrected.

## The agreement score is what makes it usable

Every line comes with a percentage that says how far the readings agree. It separates the good lines from the bad ones:

| Agreement | Turns | Words read | Right |
| --- | ---: | ---: | ---: |
| 85% and up | 11 | 46 | 35 (76%) |
| 70 to 85% | 8 | 47 | 37 (79%) |
| 55 to 70% | 7 | 35 | 18 (51%) |
| under 55% | 12 | 29 | 3 (10%) |

Here "right" means the share of the words it wrote that match the subtitle, in order.

**How to use it:** mostly trust lines at 70% and up, check the ones in the middle, and ignore those under 55%. Automatic output leaves that last group out.

A high score is not a promise. At 96%, "Listen Celia, I was young" came out as "it's silly i was young". And a line can be right but incomplete: at 99%, only "and" was read out of "Robot's memory synced and locked!"

## Two networks or four?

The same 38 turns, read by other mixes:

| Networks | Words right after the vote | Best sentence by a single network, if you could always pick it |
| --- | ---: | ---: |
| 1: Auto-AVSR (19.1%) | 87 of 203 | 78 |
| 1: BRAVEn | 88 | 94 |
| 2: both Auto-AVSR networks, as in version 0.1 | 85 | 84 |
| **2: Auto-AVSR (19.1%) and BRAVEn, the quick choice** | **93** | **99** |
| 4: all of them, the thorough choice | 91 | 102 |

- **Different beats many.** Auto-AVSR and BRAVEn were built and trained in different ways, so they fail on different lines.
- **Four networks did not find more words than two on this film.** They cost 3 GB and twice the time. What you get is more sentences for your AI to choose from on hard lines, and nobody has measured yet whether an AI makes use of that.
- **These differences are small.** A few words out of 203 can be luck.

### Names you know in advance

`expect` takes names and words that may come up, and gives each a small head start. We tested it on one network at a time, with the names and rare words that really occur in the film:

| | Expected words right, before | After | Written where nobody said them, before | After |
| --- | ---: | ---: | ---: | ---: |
| Auto-AVSR, 24 turns | 6 | 6 | 1 | 1 |
| BRAVEn, 13 turns | 2 | 4 | 0 | 0 |

So it helps a little and did no harm here. A stronger push found more names, but it also wrote names that nobody had said, so we left it at this strength. With a list of wrong names, one false word appeared in 37 turns.

## Every line

Highest agreement first. "Right" counts the words that were actually said.

| Time | Actually said | Read from the lips | Agreement | Right | Mouth |
| ---: | --- | --- | ---: | ---: | ---: |
| 6:23 | You broke my heart. | you broke my heart | 100% | 4 of 4 | 164 px |
| 5:25 | ...and I just want to be awesome in space. | i just want to be awesome in space | 100% | 8 of 9 | 160 px |
| 0:50 | Robot's memory synced and locked! | and | 99% | 1 of 5 | 74 px |
| 5:18 | We have to follow our passions. | we have to follow our passion | 98% | 5 of 6 | 161 px |
| 3:21 | Well that's perfect. | well that's perfect | 98% | 3 of 3 | 50 px |
| 5:56 | Listen Celia, I was young... | it's silly i was young | 96% | 3 of 5 | 91 px |
| 3:44 | Nothing to worry about. Thom. | worry about some | 95% | 2 of 5 | 75 px |
| 6:47 | I'm sorry. | i'm sorry i'm sorry | 93% | 2 of 2 | 62 px |
| 3:53 | Now. | now | 92% | 1 of 1 | 75 px |
| 3:19 | We should have about ten minutes... | we're going to start after about ten minutes | 90% | 3 of 6 | 134 px |
| 4:05 | Remind her what love is. | what love is | 85% | 3 of 5 | 55 px |
| 0:27 | ...you have your robotics, and I just want to be awesome in space. | bodies and i just want to be awesome as patients | 84% | 7 of 13 | 33 px |
| 5:47 | Why don't you just admit that you're freaked out by my robot hand? | why don't you just admit that your | 80% | 6 of 13 | 120 px |
| 6:27 | You forgot me on earth. | you forgot me on earth | 79% | 5 of 5 | 131 px |
| 4:56 | Memory overwrite in progress! | memory of | 78% | 1 of 4 | 68 px |
| 2:11 | I heard you guys talking last night. | i heard you guys talking last night | 75% | 7 of 7 | 56 px |
| 5:59 | ...and a dick. But that's no reason to destroy the world. | and did but that's no reason to destroy | 74% | 7 of 11 | 91 px |
| 6:30 | I should just crush you. | i don't just to congratulate you | 73% | 3 of 5 | 161 px |
| 4:52 | ...and, action! | and accidentally | 72% | 1 of 2 | 57 px |
| 4:00 | Be tender to her. Be honest! Eh- be tender. | well be tender to be honest be tender we might | 67% | 7 of 9 | 55 px |
| 0:38 | I'm freaked out! I have nightmares that I'm being chased... | freaked out i'm having nightmares | 66% | 3 of 10 | 17 px |
| 0:30 | Why don't you just admit that you're freaked out by my robot hand? | why don't you just accept my letter | 66% | 5 of 13 | 24 px |
| 6:05 | Why does he do this? | we did you know this | 64% | 1 of 5 | 71 px |
| 3:23 | We're on in one! All systems go! Yeah you, go! | one systems | 64% | 2 of 10 | 65 px |
| 6:06 | We already tried that one! | i don't know | 61% | 0 of 5 | 71 px |
| 3:17 | How's it looking, Barley? | i said barney | 59% | 0 of 4 | 46 px |
| 1:01 | This is pretty freaky. | that's what i'm going to about | 54% | 0 of 4 | 167 px |
| 6:14 | Whoaaa! | a | 53% | 0 of 1 | 158 px |
| 6:21 | Nooooo! | no no | 51% | 0 of 1 | 169 px |
| 5:16 | Look Celia. | large ceiling | 50% | 0 of 2 | 161 px |
| 3:13 | Of course you're ready, you're a rockstar. | don't cross the | 48% | 0 of 7 | 46 px |
| 6:29 | I know. | right | 45% | 0 of 2 | 140 px |
| 3:51 | There she is. | i know | 42% | 0 of 3 | 75 px |
| 6:26 | I know. | i'm don't know | 41% | 1 of 2 | 163 px |
| 5:39 | Okay, they're coming. Two minutes left! | something what need to exciting | 37% | 0 of 6 | 125 px |
| 5:02 | Ohp- Sorry! Sorry. | sorry sorry | 32% | 2 of 3 | 72 px |
| 6:50 | Good ad-lib. | thank | 19% | 0 of 3 | 122 px |
| 6:11 | Abort! Cut! | jazzy | 18% | 0 of 2 | 70 px |

## What the misses teach

- **Names fail.** "Listen, Celia" became "it's silly", and "Look, Celia" became "large ceiling". Both are close matches on the lips. This is where your AI model helps: it can know the name from context.
- **Short shouts fail.** "Whoa!", "Abort! Cut!" and "Sorry!" give the networks nothing to hold on to.
- **Lines cut off by an edit look worse than they are.** "Why don't you just admit that your" is almost perfect, but the subtitle runs on after the camera has left the speaker, so the rest counts as missed.
- **Size is not everything.** A 17 px mouth gave "freaked out", correctly. A 167 px one gave nonsense.

## With an AI model on top

This test is older: it used the two Auto-AVSR networks of version 0.1, and has not been repeated with the new ones. One silent minute of the same film, 53 subtitled words with the speaker in view. Each run was a fresh Claude Sonnet 5.6 that saw only the server and its images.

| Who chose the words | Right | Written |
| --- | ---: | ---: |
| Networks alone | 13 | 24 |
| Sonnet, run 1 | 9 | 22 |
| Sonnet, run 2 | 9 | 26 |
| Sonnet, run 3, told to start from the draft | 12 | 35 |

**The model did not beat the networks here.** In runs 1 and 2 it dropped drafts that were partly right. After those, the instructions changed to keep the draft unless a guess clearly wins, and run 3 lost less. It still turned a correct "what love is" into "that's what life is" on a lead of 4 points, so the bar is now 6. That last change has not been tested with a model yet.

This is one hard minute, so it says little about models in general. Face tracking and scoring also changed between runs 1 and 2. In run 3 the model recognised the film. It said it used no remembered lines, and every right word in its text was already in a draft.

## Fine print

- One film and a small sample. Expect better on a steady interview and worse on a dark crowd shot.
- We chose the pair of networks and how much each one counts by looking at this same film, so 46% is on the friendly side. In 10 studio clips we also tried, the new pair was no better than the old one (29 against 33 of 60 words).
- Subtitles are not a perfect transcript, and their timing is rough.
- In [somebody else's blind test](https://x.com/altryne/status/2133065738084876742), with other software, GPT-6.3 Astra went from 8.2% of words alone to 71.7% with four lip-reading networks and context.

## Test it on your own footage

Any video with subtitles works. The sound is ignored.

```bash
git clone https://github.com/OLLAMA123/LipSync && cd LipSync && uv sync --extra reader
```

```bash
uv run python benchmarks/subtitles.py film.mp4 film.srt --range 0-180
```

Add `--networks 4` for all four. It prints the same tables as above. The raw results are in [`tears-of-steel.json`](../benchmarks/results/tears-of-steel.json) and, with four networks, in [`tears-of-steel-4-networks.json`](../benchmarks/results/tears-of-steel-4-networks.json).

<sub>Tears of Steel: (CC) Blender Foundation | mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).</sub>
