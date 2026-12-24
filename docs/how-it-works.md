# How AI lip reading works

What happens between a silent video and a finished one with speech bubbles, and why each step is there. For results, see [accuracy](accuracy.md).

## Why you cannot just show a model the video

A frontier model is a poor lip reader on its own, for three reasons:

1. **The mouth is tiny.** In a 1080p shot of two people, a mouth is 30 to 60 pixels wide. Models shrink large images before looking, so little is left of it.
2. **Speech is fast.** People say 4 to 6 syllables a second. Models usually sample a video at a few frames a second or fewer, which skips whole words.
3. **Much of speech is invisible.** Different sounds look the same on the lips, so there are always several sentences that fit.

LipSync handles the first two with cropping and timing. For the third it combines networks trained on lip reading with a language model that understands the scene.

## Step by step

### 1. Find the faces

MediaPipe finds every face and puts 478 points on it, in every frame. LipSync links the faces into people (A, B, C...), detects cuts, and recognises somebody who looks away and comes back within a shot. After a cut everyone gets a new letter, because guessing wrong there would put words in the wrong mouth. Your AI model sees a labelled frame of each shot and can say "C is A again".

### 2. Find who is speaking, and when

A moving mouth is not always speech. LipSync measures how quickly the lip shape changes. Speech peaks well above listening, smiling or turning the head, and the bar rises for small mouths, where the measurement is noisier. The result is a list of turns, such as `A2 2.29-4.33`.

### 3. Let the networks draft

Two open [Auto-AVSR](https://github.com/mpc001/auto_avsr) networks, trained for lip reading, read each turn:

- The mouth is cropped from the original pixels, levelled, and played at 25 frames a second, as in their training.
- Each network reads three views: as is, mirrored, and slightly wider. A word that changes between views was a guess.
- They get 0.3 seconds of extra context on each side, which helps with the first and last words.

### 4. Vote

All the readings are lined up word by word and vote. The stronger network counts double. What your model gets is short:

```text
A2 2.29-4.33 opens 4x (fair): 98% we have to follow our passion
A1 3.54-5.46 opens 3x (fair): 78% {that's|it's|listen} silly i was young
```

The percentage is how far the readings agree, and it [tracks how many words are right](accuracy.md). `{a|b}` is a word they split on.

The second line shows why a language model belongs here. No network got it, but "listen" and "silly" together point to a name: "**Listen, Celia**, I was young". That is the real line.

### 5. Look closer

For doubtful words the model asks for a lip strip: the moments where the lips move, in order, with timestamps.

![Lip strip with 25 mouth crops and cyan bars marking closed lips](../demo/lip-strip.jpg)

Cyan bars mark frames where the lips measurably touch. Those are p, b or m, and they are the most reliable anchors in lip reading.

### 6. Score the guesses

The model writes several full sentences, and `score` asks the networks how well each one explains the video, next to their own draft. A correction for length keeps short words from winning just because they are short: in our test it moved the true line to first place in 61% of 36 turns instead of 31%. When the winner led by more than 6 points it was right 17 times out of 18, and by less than 3 only 3 times out of 14.

Without the networks, `score` compares the mouth shapes each sentence should make with the measured ones.

### 7. Render

Every word gets a time from the networks' alignment. Bubbles follow the head, stay clear of faces and of each other, and light up each word as it is spoken. Uncertain words get a dotted underline, and a bubble that is mostly a guess carries a "?" badge.

## Sounds that look the same

These groups cannot be told apart from video alone, by people or by AI:

| Looks like | Sounds | Example |
| --- | --- | --- |
| Lips shut | p, b, m | pat, bat, mat |
| Lower lip under teeth | f, v | fan, van |
| Tongue near teeth | t, d, n, l, s, z, th | tie, die, lie, sigh |
| Pushed forward | sh, ch, j | share, chair |
| Back of the mouth | k, g, h, ng | coat, goat |
| Rounded | w, r | wed, red |

This is why any honest lip reader gives you a confidence, and why context matters so much.

## Token cost

Claude bills images in 28 px patches, so every strip is cut to whole patches and near-identical frames are skipped.

| Detail level | Frames kept | Size of each | 3 seconds of speech |
| --- | ---: | --- | ---: |
| `normal` | up to 12.5 a second | 112 x 84 px | about 500 tokens |
| `high` | up to 25 a second | 168 x 140 px | about three times that |

One sheet never exceeds 1,520 tokens. The same frames at full 1080p would cost about 2,700 tokens *each*.
