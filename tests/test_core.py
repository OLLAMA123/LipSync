import json

import numpy as np
import pytest

from lipreading_mcp import fit, lips, merge, render, strips
from lipreading_mcp.media import MediaError, frames, probe

from .conftest import FPS, talking_face


def line(person, text, start=1.0, end=3.0):
    words = fit.word_times(lips.measure(person), FPS, 0, render.plain(text))
    return render.Line(person.label, text, start, end, words)


def test_probe_and_frames_keep_time(clip):
    assert (clip.width, clip.height, clip.fps, clip.audio) == (640, 480, 25.0, False)
    assert sum(1 for _ in frames(clip.path, 25, (64, 48), 1.0, 2.0)) == 50
    with pytest.raises(MediaError):
        probe("/nope.mp4")


def test_turn_covers_the_talking_part():
    (t,) = lips.find_turns([talking_face()], FPS, offset=10.0)
    assert t.id == "A1" and t.readable == "good"
    assert abs(t.start - 11.0) < 0.4 and abs(t.end - 13.0) < 0.4
    assert 6 <= t.syllables <= 9  # it opens 8 times


def test_a_still_face_is_silent():
    assert lips.find_turns([talking_face(talk=(9, 9))], FPS, 0) == []


def test_small_mouths_are_flagged():
    (t,) = lips.find_turns([talking_face(height=40)], FPS, 0) or [None]
    assert t is None or t.readable.startswith("poor")


def test_timeline_marks_closures():
    p = talking_face()
    codes = lips.timeline(lips.measure(p), 25, 75, 1.0, FPS)
    assert codes.count("M") >= 6


def test_strip_tokens_match_the_image(clip):
    import io

    from PIL import Image

    p = talking_face()
    jpeg, n, tokens, covered = strips.lip_sheet(clip, p, lips.measure(p), FPS, 0, 1.0, 3.0)
    size = Image.open(io.BytesIO(jpeg)).size
    assert size[0] % 28 == 0 and size[1] % 28 == 0
    assert tokens == size[0] * size[1] // 784 <= 1520
    assert n >= 20 and covered == pytest.approx(3.0, abs=0.1)


def test_vote_keeps_agreement_and_shows_splits():
    r = merge.Reading
    slots = merge.vote([r("i think you're right", 1), r("i thing you're right", 0.6), r("i think your right", 0.5)])
    votes = merge.tally(slots)
    assert [w for w, *_ in votes] == ["i", "think", "you're", "right"]
    assert votes[0][1] == 1.0 and votes[1][2] == ["thing"]
    assert merge.compact(votes) == "i {think|thing} {you're|your} right"
    assert merge.agreement(votes) == pytest.approx(0.87, abs=0.01) and merge.agreement([]) == 0


def test_vote_handles_missing_and_extra_words():
    r = merge.Reading
    slots = merge.vote([r("we should go now", 1), r("we go now", 1), r("we should go right now", 1)])
    assert " ".join(w for w, *_ in merge.tally(slots)) == "we should go now"
    assert merge.vote([]) == [] and merge.tally([]) == []


def test_shape_score_prefers_matching_closures():
    """Four 'bah' closures a second should beat a sentence with no lip contact at all."""
    m = lips.measure(talking_face(seconds=2, talk=(0, 2)))
    assert fit.score(m, "papa mama papa mama") > fit.score(m, "yes we see these keys")
    assert fit.score(m, "") == 0


def test_word_times_are_ordered():
    p = talking_face()
    t = fit.word_times(lips.measure(p), FPS, 5.0, "one two, three four!")
    assert [w for w, *_ in t] == ["one", "two,", "three", "four!"]
    assert t[0][1] == 5.0 and all(a[2] == b[1] for a, b in zip(t, t[1:], strict=False))


def test_brackets_mark_unsure_words():
    assert render.parse("I [think so] maybe [not].") == [
        ("I", False),
        ("think", True),
        ("so", True),
        ("maybe", False),
        ("not.", True),
    ]
    assert render.plain("I [think so]") == "I think so"


@pytest.mark.parametrize("theme", render.THEMES)
def test_every_theme_paints_only_when_someone_speaks(clip, theme):
    p = talking_face()
    s = render.Scene(clip, [p], FPS, 0, [line(p, "hello [there] everyone")], theme=theme, label=False)
    blank = np.full((s.size[1], s.size[0], 3), 90, np.uint8)
    assert (s.paint(blank.copy(), 0.2) == blank).all()
    during = s.paint(blank.copy(), 2.0)
    assert (during != blank).any()
    color = during[np.abs(during.astype(int) - 90).max(2) > 60]
    assert len(color) > 500


def rect(b, i):
    (w, h), c = b.size, b.path[i]
    return c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2


def test_bubbles_avoid_faces_edges_and_each_other(clip):
    a, b = talking_face("A", (170, 260)), talking_face("B", (470, 260))
    long = "this is a rather long sentence, that has to wrap onto several rows and then a second page as well"
    s = render.Scene(clip, [a, b], FPS, 0, [line(a, long), line(b, long)])
    r = [rect(x, 50) for x in s.bubbles]
    W, H = s.size
    for x0, y0, x1, y1 in r:
        assert x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H
    overlap = min(r[0][2], r[1][2]) - max(r[0][0], r[1][0]), min(r[0][3], r[1][3]) - max(r[0][1], r[1][1])
    assert min(overlap) <= 1
    eyes = 260 * s.scale - 160 * s.scale * 0.12
    for (x0, y0, x1, y1), cx in zip(r, (170 * s.scale, 470 * s.scale), strict=True):
        assert not (x0 < cx < x1 and y0 < eyes < y1)
    assert len(s.bubbles[0].pages) >= 2
    assert sum(len(p.words) for p in s.bubbles[0].pages) == len(long.split())


def test_same_name_same_colour_after_a_cut():
    people = [talking_face("A"), talking_face("B"), talking_face("C", first=100)]
    who = render.speakers(people, {"A": "Sam", "C": "Sam"})
    assert who["A"] == who["C"] and who["A"][1] != who["B"][1]


def test_subtitle_formats():
    p = talking_face()
    lines = [line(p, "hello [there]")]
    srt = render.subtitles(lines, {"A": "Sam"}, "srt")
    assert srt.startswith("1\n00:00:01,000 --> 00:00:03,000\nSam: hello [there]\n")
    vtt = render.subtitles(lines, {"A": ""}, "vtt")
    assert vtt.startswith("WEBVTT\n\n1\n00:00:01.000 --> 00:00:03.000\nhello [there]\n")
    data = json.loads(render.subtitles(lines, {"A": ""}, "json"))
    assert data[0]["speaker"] == "A" and data[0]["text"] == "hello there"
    assert [w["uncertain"] for w in data[0]["words"]] == [False, True]


def test_a_letter_as_name_links_people_without_showing_it():
    people = [talking_face("A"), talking_face("B"), talking_face("C", first=100)]
    who = render.speakers(people, {"C": "A"})
    assert who["A"] == who["C"] == ("", render.COLORS[0])
    who = render.speakers(people, {"A": "Sam", "C": "A"})
    assert who["C"] == who["A"] and who["C"][0] == "Sam"


def test_someone_who_looks_away_keeps_their_identity():
    from lipreading_mcp.faces import _reconnect

    people = [
        talking_face("A", (170, 260)),
        talking_face("B", (175, 262), first=150),
        talking_face("C", (520, 260), first=150),
    ]
    _reconnect(people, [0], FPS)
    assert [p.again for p in people] == ["", "A", ""]
    people[1].again = ""
    _reconnect(people, [0, 140], FPS)  # a cut in between: could be anyone
    assert people[1].again == ""


def test_bubble_outlives_a_lost_face_but_not_the_shot(clip):
    p = talking_face(seconds=2.4, talk=(1.0, 2.4))
    said = line(p, "I kept talking after turning away", 1.0, 3.5)
    assert render.Scene(clip, [p], FPS, 0, [said]).bubbles[0].hide > 3.5
    assert render.Scene(clip, [p], FPS, 0, [said], cuts=[0, 75]).bubbles[0].hide == pytest.approx(3.05)


def test_cast_sheet_shows_every_shot(clip):
    import io

    from PIL import Image

    people = [talking_face("A", seconds=1.6), talking_face("B", seconds=1.6, first=50)]
    one, _ = strips.cast(clip, people[:1], FPS, 0, [0], {"A"})
    two, tokens = strips.cast(clip, people, FPS, 0, [0, 50], {"A"})
    w, h = Image.open(io.BytesIO(two)).size
    assert Image.open(io.BytesIO(one)).size == (640, 480)
    assert (w, h) == (728, 280) and tokens == 260


def test_networks_get_a_lead_in_but_never_the_next_turn(clip):
    from lipreading_mcp.jobs import Job

    job = Job("x", clip.path, clip, 0.0, 4.0, 6)
    job.people, job.fps = [talking_face(seconds=4.0)], FPS
    turn = lambda id, a, b: lips.Turn(id=id, who="A", start=a, end=b, mouth_px=60, yaw=0, syllables=3)  # noqa: E731
    job.turns = [turn("A1", 0.1, 1.0), turn("A2", 1.2, 2.0), turn("A3", 3.0, 3.9)]
    assert [job.window(t) for t in job.turns] == [(0.0, 1.1), (1.1, 2.3), (2.7, 4.0)]


def test_shaky_drafts_show_whole_alternatives():
    from lipreading_mcp.jobs import _uncertain, draft_text

    t = lips.Turn(id="A1", who="A", start=0, end=1, mouth_px=60, yaw=0, syllables=3)
    t.draft, t.options = "it's silly", ["listen to that"]
    t.votes = [["it's", 0.5, ["listen"]], ["silly", 0.4, []]]
    assert draft_text(t) == "45% it's silly / listen to that"
    assert _uncertain(t) == ""  # too weak to show without a judge
    t.votes = [["it's", 0.9, []], ["silly", 0.5, ["listen"]]]
    assert draft_text(t) == "70% it's {silly|listen} / listen to that" and _uncertain(t) == "It's [silly]"
    t.options = ["it's listen"]  # nothing the split word does not show already
    assert draft_text(t) == "70% it's {silly|listen}"
    t.votes = [["it's", 0.95, []], ["silly", 0.9, []]]
    assert draft_text(t) == "92% it's silly / it's listen"
    t.votes = [[w, 0.9, []] for w in "well i think i'm in".split()]
    assert _uncertain(t) == "Well I think I'm in"
    t.votes = [["i", 0.9, []], ["just", 0.9, []]]
    assert _uncertain(t) == "I just"


def test_download_errors_say_what_to_do():
    from lipreading_mcp.media import _why

    bot = _why("ERROR: [youtube] abc: Sign in to confirm you're not a bot. Use --cookies-from-browser or --cookies")
    assert "signed-in" in bot and "give you the file" in bot and "--cookies" not in bot
    assert "network" in _why("ERROR: Unable to connect to proxy: Tunnel connection failed: 403")
    assert "HTTP Error 404" in _why("ERROR: HTTP Error 404: Not Found")


def test_a_face_passing_in_front_is_a_new_person():
    from lipreading_mcp.faces import _is_someone_else

    def face(x, height, squeeze=1.0):
        points = talking_face(center=(x, 240), height=height, seconds=0.1).points[0].copy()
        points[[1, 168, 6, 152, 10], 1] += np.array([0, -20, -10, 25, 0]) * (squeeze - 1) * 4
        points[[234, 454, 127, 356]] = [[x - 60 * squeeze, 240], [x + 60, 240], [x - 58 * squeeze, 220], [x + 58, 220]]
        return points

    still = [face(300, 160) for _ in range(4)]
    assert not _is_someone_else(still, face(304, 160))
    assert not _is_someone_else(still, face(340, 160))  # the camera shakes
    assert not _is_someone_else(still, face(303, 160, 1.6))  # the head turns
    assert _is_someone_else(still, face(340, 175, 1.6))  # somebody else
    walking = [face(300 + 40 * i, 160) for i in range(4)]
    assert not _is_someone_else(walking, face(460, 160, 1.6))


def test_a_twitch_of_closed_lips_is_not_a_turn():
    p = talking_face(seconds=0.8, talk=(0.0, 0.8))
    assert lips.find_turns([p], FPS, 0.0)
    inner = lips.LIPS_INNER
    p.points[:, inner, 1] = p.points[:, inner, 1].mean(1, keepdims=True)
    p.shapes[:, [38, 46]] = (np.sin(np.arange(len(p.shapes)) * 1.5)[:, None] > 0) * 1.0
    p.points[:, 61, 0] -= (np.arange(len(p.points)) % 3) * 9
    assert not lips.find_turns([p], FPS, 0.0)


def test_a_judge_sees_every_network_when_they_disagree():
    from lipreading_mcp.jobs import draft_text

    said = ["i saw you last night", "i heard you guys talking last night", "it's an extraordinary sight"]
    t = lips.Turn("A1", "A", 0, 2, 50, 0, 5)
    t.draft, t.options, t.votes = said[0], said[1:], [["i", 0.5, []]]
    assert draft_text(t) == "50% " + " / ".join(said)
    t.draft, t.options = "it's silly i was young", ["silly i was young", "listen to that i was young"]
    t.votes = [[w, 0.9, []] for w in t.draft.split()]
    assert draft_text(t) == "90% it's silly i was young / listen to that i was young"
