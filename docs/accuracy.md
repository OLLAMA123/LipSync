# How accurate is AI lip reading? Every line, misses included

Most lip-reading demos show you the hits. This page shows everything the LipSync networks read in one test, so you can judge what to expect.

## The test

The first 6 minutes 52 seconds of the short film [Tears of Steel](https://mango.blender.org), without its sound. It is a hard case: fast cuts, moving cameras, half-turned heads, dim rooms, and mouths as small as 17 pixels. Every English subtitle was compared with what the networks read from the lips of whoever was on screen at that moment.

- 55 subtitled lines or groups of lines. In 17 of them no speaker's lips could be tracked, because they were off camera, turned away or too brief.
- 38 speaking turns were read, with 203 words in them.
- **85 of 203 words were right: 42%.**

This is the networks alone. No AI model reviewed the drafts, and nothing was corrected.

## The agreement score is what makes it usable

Every line comes with a percentage that says how far the readings agree. It separates the good lines from the bad ones:

| Agreement | Turns | Words read | Right |
| --- | ---: | ---: | ---: |
| 85% and up | 11 | 44 | 38 (86%) |
| 70 to 85% | 6 | 29 | 17 (59%) |
| 55 to 70% | 10 | 49 | 26 (53%) |
| under 55% | 11 | 28 | 4 (14%) |

Here "right" means the share of the words it wrote that match the subtitle, in order.

**How to use it:** mostly trust lines at 85% and up, check the ones in the middle, and ignore those under 55%. Automatic output leaves that last group out.

A high score is not a promise. At 71%, "This is pretty freaky" came out as "that's what i'm going to do". And a line can be right but incomplete: at 89%, only "and" was read out of "Robot's memory synced and locked!"

## Every line

Highest agreement first. "Right" counts the words that were actually said.

| Time | Actually said | Read from the lips | Agreement | Right | Mouth |
| ---: | --- | --- | ---: | ---: | ---: |
| 6:23 | You broke my heart. | you broke my heart | 100% | 4 of 4 | 164 px |
| 3:21 | Well that's perfect. | well that's perfect | 100% | 3 of 3 | 50 px |
| 3:53 | Now. | now | 99% | 1 of 1 | 75 px |
| 5:18 | We have to follow our passions. | we have to follow our passion | 98% | 5 of 6 | 161 px |
| 5:25 | ...and I just want to be awesome in space. | and i just want to be awesome in space | 95% | 9 of 9 | 160 px |
| 3:44 | Nothing to worry about. Thom. | worry about some | 92% | 2 of 5 | 75 px |
| 0:50 | Robot's memory synced and locked! | and | 89% | 1 of 5 | 74 px |
| 4:05 | Remind her what love is. | what love is | 87% | 3 of 5 | 55 px |
| 5:56 | Listen Celia, I was young... | it's silly i was young | 87% | 3 of 5 | 91 px |
| 6:27 | You forgot me on earth. | you forgot me on earth | 87% | 5 of 5 | 131 px |
| 6:47 | I'm sorry. | i'm sorry i'm sorry | 86% | 2 of 2 | 62 px |
| 4:52 | ...and, action! | and accidentally | 83% | 1 of 2 | 57 px |
| 5:47 | Why don't you just admit that you're freaked out by my robot hand? | why don't you just admit that your | 81% | 6 of 13 | 120 px |
| 0:38 | I'm freaked out! I have nightmares that I'm being chased... | freaked out | 76% | 2 of 10 | 17 px |
| 5:59 | ...and a dick. But that's no reason to destroy the world. | and dick but that's no reason to | 74% | 7 of 11 | 91 px |
| 6:05 | Why does he do this? | we need to know this | 73% | 1 of 5 | 71 px |
| 1:01 | This is pretty freaky. | that's what i'm going to do | 71% | 0 of 4 | 167 px |
| 0:27 | ...you have your robotics, and I just want to be awesome in space. | robotics and i just want to be awesome space | 69% | 9 of 13 | 33 px |
| 4:56 | Memory overwrite in progress! | memory over | 69% | 1 of 4 | 68 px |
| 6:06 | We already tried that one! | i don't know | 69% | 0 of 5 | 71 px |
| 6:21 | Nooooo! | no | 67% | 0 of 1 | 169 px |
| 2:11 | I heard you guys talking last night. | i don't you i saw you last night | 66% | 4 of 7 | 56 px |
| 3:19 | We should have about ten minutes... | we're going to start off about ten minutes | 65% | 3 of 6 | 134 px |
| 6:30 | I should just crush you. | i took just congratulate you | 63% | 3 of 5 | 161 px |
| 6:26 | I know. | i don't know | 58% | 2 of 2 | 163 px |
| 3:51 | There she is. | i don't know | 57% | 0 of 3 | 75 px |
| 0:30 | Why don't you just admit that you're freaked out by my robot hand? | why don't you just let get it | 56% | 4 of 13 | 24 px |
| 4:00 | Be tender to her. Be honest! Eh- be tender. | well possessed we'll be honest we might | 54% | 2 of 9 | 55 px |
| 6:29 | I know. | all right | 52% | 0 of 2 | 140 px |
| 3:23 | We're on in one! All systems go! Yeah you, go! | one some | 50% | 1 of 10 | 65 px |
| 3:13 | Of course you're ready, you're a rockstar. | the cross | 47% | 0 of 7 | 46 px |
| 5:16 | Look Celia. | it's a large ceiling | 45% | 0 of 2 | 161 px |
| 5:39 | Okay, they're coming. Two minutes left! | something that's really exciting | 39% | 0 of 6 | 125 px |
| 3:17 | How's it looking, Barley? | i said lord | 37% | 0 of 4 | 46 px |
| 6:14 | Whoaaa! | okay | 32% | 0 of 1 | 158 px |
| 6:11 | Abort! Cut! | yes | 30% | 0 of 2 | 70 px |
| 5:02 | Ohp- Sorry! Sorry. | sorry | 24% | 1 of 3 | 72 px |
| 6:50 | Good ad-lib. | so | 24% | 0 of 3 | 122 px |

## What the misses teach

- **Names fail.** "Listen, Celia" became "it's silly", and "Look, Celia" became "it's a large ceiling". Both are close matches on the lips. This is where your AI model helps: it can know the name from context.
- **Short shouts fail.** "Whoa!", "Abort! Cut!" and "Sorry!" give the networks nothing to hold on to.
- **Lines cut off by an edit look worse than they are.** "Why don't you just admit that you're" was read almost perfectly, but the subtitle runs on after the camera has left the speaker, so the rest counts as missed.
- **Size is not everything.** A 17 px mouth gave "freaked out", correctly. A 167 px one gave nonsense.

## With an AI model on top

One silent minute of the same film, 53 subtitled words with the speaker in view. Each run was a fresh Claude Sonnet 5.6 that saw only the server and its images.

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
- Some settings were chosen while looking at 26 of the 38 turns. The other 12 are a fairer check, and also harder shots: 16 of 62 words right (26%), and 10 of the 11 words written at 85% agreement or more.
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

It prints the same tables as above. The raw results for this page are in [`benchmarks/results/tears-of-steel.json`](../benchmarks/results/tears-of-steel.json).

<sub>Tears of Steel: (CC) Blender Foundation | mango.blender.org, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).</sub>
