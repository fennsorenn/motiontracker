"""The authored key poses (see `keyposes`): matched by eye to the owner's hands-v1 recording."""

from .keyposes import fingers, hand, px

import math


def toward(deg):
    """A relative hand facing the other one (frame "hand"), its fingers converging on the other hand's by `deg`:
    (d, n) in the other hand's axes."""
    a = math.radians(deg)
    return (math.cos(a), 0.0, -math.sin(a)), (-math.sin(a), 0.0, -math.cos(a))


def palm(d, thumb, side="l"):
    """(d, n) of a hand along d whose thumb side points along `thumb` (body frame): n = d x thumb for the left
    hand, the opposite for the right."""
    s = 1.0 if side == "l" else -1.0
    n = (s * (d[1] * thumb[2] - d[2] * thumb[1]), s * (d[2] * thumb[0] - d[0] * thumb[2]), s * (d[0] * thumb[1] - d[1] * thumb[0]))
    return d, n


def mir(v):
    """A body-frame vector mirrored to the other side of the body."""
    return (-v[0], v[1], v[2])


# flat hand, fingers together, thumb beside the index finger in the palm plane
# (MHR's rest hand is arched across: index, ring and little finger are bent back a little so all tips lie level)
FLAT = fingers(index=(-0.07, 0, 0), middle=(0.02, 0, 0), ring=(-0.02, 0, 0), pinky=(0.0, 0, 0),
               spread=(0.03, 0.0, -0.02, -0.05), thumb=("target", 9.5, 5.5, 0.0))

# open hand, fingers straight and a little apart, thumb relaxed beside it
OPEN = fingers(index=(0.03, 0.05, 0.03), middle=(0.03, 0.05, 0.03), ring=(0.03, 0.05, 0.03), pinky=(0.03, 0.05, 0.03),
               spread=(0.1, 0.03, -0.05, -0.15), thumb=("target", 8.5, 7.0, 1.5))
# open hand, fingers fanned out, thumb out to the side
SPLAY = fingers(index=(0.0, 0.02, 0.02), middle=(0.0, 0.02, 0.02), ring=(0.0, 0.02, 0.02), pinky=(0.0, 0.02, 0.02),
                spread=(0.28, 0.08, -0.12, -0.35), thumb=("target", 6.5, 9.5, 1.0))
# steeple: fingers long and a little curved, fanned out; the thumb reaching in toward the other thumb
TENT = fingers(index=(0.1, 0.15, 0.1), middle=(0.12, 0.18, 0.12), ring=(0.14, 0.2, 0.12), pinky=(0.16, 0.2, 0.12),
               spread=(0.2, 0.05, -0.1, -0.3), thumb=("target", 8.0, 4.5, 6.0))
TENT_INDEX_UP = fingers(index=(-0.35, 0.03, 0.03), middle=(0.12, 0.18, 0.12), ring=(0.14, 0.2, 0.12), pinky=(0.16, 0.2, 0.12),
                        spread=(0.3, 0.05, -0.1, -0.3), thumb=("target", 8.0, 4.5, 6.0))
# the same with the fingers bent down at the knuckles (diamond held low)
TENT_DOWN = fingers(index=(0.45, 0.1, 0.05), middle=(0.6, 0.1, 0.05), ring=(0.6, 0.1, 0.05), pinky=(0.6, 0.1, 0.05),
                    spread=(0.2, 0.05, -0.1, -0.25), thumb=("target", 5.0, 9.0, 1.0))


def sym(f, d, n, anchor, at, gap, elbow=None):
    """Both hands as mirror images across the body's midplane direction (lat): the left hand along d with palm
    normal n, point `anchor` at `at`; the right hand's same point `gap` cm to the person's right."""
    dl, nl = d, n
    return {"l": hand(f, dl, nl, anchor=anchor, at=at, elbow=elbow),
            "r": hand(f, mir(dl), mir(nl), anchor=anchor, rel="l", offset=(-gap, 0, 0))}


def both(fs, dist):
    """Touch entries for the same fingers of both hands meeting tip to tip."""
    tip = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
    return [(a, f, b, tip[f], dist) for f in fs for a, b in (("l", "r"), ("r", "l"))]


def tips(fs):
    tip = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
    return [("l", tip[f], "r", tip[f]) for f in fs]


def count(pid, t_ms, finger, k, wrist, d, tip_from, label_n, rd=(1.0, 0.12, 0.25)):
    """Count-on-hand: the right index fingertip on the left hand's finger `finger` (tip point k); the left hand
    open, its palm to the body, wrist at `wrist`, along d; the right index tip sits `tip_from` (cm, body frame)
    from the touched tip."""
    return dict(id=pid, label=f"right index fingertip on the left {finger} tip (count {label_n} on the open left hand)",
                segment="count-on-hand", t_ms=t_ms, match="?", notes="",
                hands={"l": hand(SPLAY, *palm(d, (-0.45, 0.85, 0.1)), anchor=0, at=wrist),
                       "r": hand("point", *palm(rd, (-0.1, 1.0, 0.0), "r"), anchor=8, rel="l", to=k, offset=tip_from)},
                contacts=[("r", 8, "l", k)])


POSES = [
    dict(id="palms_prayer", label="palms pressed together, fingers up (prayer)", segment="palms-together", t_ms=63000,
         match="?", notes="",
         hands={"l": hand(FLAT, d=(0.03, 1.0, 0.42), n=(-1, 0, 0), anchor=9, at=px(322, 305, 26.0)),
                "r": hand(FLAT, *toward(14), anchor=12, rel="l", to=12, offset=(0, 0, 1.6), frame="hand")},
         contacts=[("l", 9, "r", 9), ("l", 12, "r", 12), ("l", 8, "r", 8), ("l", 16, "r", 16), ("l", 20, "r", 20),
                   ("l", 17, "r", 17), ("l", 1, "r", 1)]),
    dict(id="steeple_high", label="all five fingertips together, fingers fanned and pointing up and inward, index fingers on top, backs of the hands to the camera (steeple)",
         segment="fingertips", t_ms=66500, match="?", notes="",
         hands=sym(TENT, (-0.5, 0.78, 0.38), (-0.35, -0.25, -0.9), 8, px(327, 218, 24.0), 0.8),
         touch=both(("middle", "pinky"), 0.6) + both(("ring",), 1.2),
         contacts=tips(("index", "middle", "ring", "pinky"))),
    dict(id="steeple_index_lifted", label="steeple with the index fingers lifted apart (index tap, open phase)",
         segment="fingertips", t_ms=67170, match="?", notes="",
         hands=sym(TENT_INDEX_UP, (-0.5, 0.78, 0.38), (-0.35, -0.25, -0.9), 12, px(327, 250, 24.0), 0.6),
         touch=both(("ring",), 1.2) + both(("pinky",), 0.6),
         contacts=tips(("middle", "ring", "pinky"))),
    dict(id="steeple_low", label="fingertips together low in front of the belly, fingers pointing down and inward, thumbs on top, palms to the body (diamond)",
         segment="fingertips", t_ms=70000, match="?", notes="",
         hands=sym(TENT_DOWN, (-0.85, -0.05, 0.5), (-0.15, -0.9, -0.4), 12, px(323, 430, 24.0), 0.6),
         touch=both(("index",), 1.3) + both(("ring",), 0.9) + both(("pinky", "thumb"), 0.6),
         contacts=tips(("thumb", "index", "middle", "ring", "pinky"))),
    count("count_thumb", 76750, "thumb", 4, px(500, 290, 28.0), (-0.6, -0.75, 0.2), (-0.45, -0.25, 0.25), 1),
    count("count_index", 79000, "index", 8, px(510, 300, 28.0), (-0.65, -0.7, 0.2), (-0.5, 0.0, 0.25), 2),
    count("count_middle", 80250, "middle", 12, px(480, 290, 28.0), (-0.7, -0.65, 0.2), (-0.5, 0.0, 0.25), 3),
    count("count_ring", 81500, "ring", 16, px(465, 245, 28.0), (-0.9, -0.38, 0.2), (-0.5, -0.1, 0.25), 4, rd=(1.0, 0.2, 0.25)),
    count("count_pinky", 82750, "pinky", 20, px(460, 215, 28.0), (-0.92, -0.3, 0.2), (-0.4, -0.3, 0.25), 5, rd=(1.0, 0.3, 0.25)),
    dict(id="rub_right_forward", seed="palms_prayer", label="palms together, fingers pointing forward-down, right hand slid forward (rubbing)",
         segment="rub-clap", t_ms=84000, match="?", notes="",
         hands={"l": hand(FLAT, d=(0.2, -0.3, 0.93), n=(-0.9, 0.4, 0.0), anchor=9, at=(-3.0, -16.5, 36.0)),
                "r": hand(FLAT, *toward(14), anchor=12, rel="l", to=12, offset=(2.5, 0, 1.1), frame="hand")},
         contacts=[("l", 9, "r", 9), ("l", 12, "r", 11), ("l", 5, "r", 5)]),
    dict(id="rub_right_back", seed="palms_prayer", label="palms together, fingers pointing forward-down, right hand slid back (rubbing)",
         segment="rub-clap", t_ms=84750, match="?", notes="",
         hands={"l": hand(FLAT, d=(0.2, -0.3, 0.93), n=(-0.9, 0.4, 0.0), anchor=9, at=(-3.0, -16.5, 36.0)),
                "r": hand(FLAT, *toward(14), anchor=12, rel="l", to=12, offset=(-2.5, 0, 1.9), frame="hand")},
         contacts=[("l", 9, "r", 9), ("l", 11, "r", 12), ("l", 5, "r", 5)]),
    dict(id="clap_open", seed="palms_prayer", label="flat hands facing each other a hand's width apart (clap, open phase)", segment="rub-clap",
         t_ms=85750, match="?", notes="",
         hands={"l": hand(FLAT, d=(0.1, -0.3, 0.93), n=(-0.9, 0.4, 0.0), anchor=9, at=(2.0, -16.5, 36.0)),
                "r": hand(FLAT, *toward(0), anchor=9, rel="l", to=9, offset=(0, 0, 10.0), frame="hand")}),
    dict(id="clap_closed", seed="palms_prayer", label="flat hands meeting palm to palm (clap, contact)", segment="rub-clap", t_ms=88000,
         match="?", notes="",
         hands={"l": hand(FLAT, d=(0.2, -0.3, 0.93), n=(-0.9, 0.4, 0.0), anchor=9, at=(-3.0, -16.5, 36.0)),
                "r": hand(FLAT, *toward(14), anchor=12, rel="l", to=12, offset=(0, 0, 1.6), frame="hand")},
         contacts=[("l", 9, "r", 9), ("l", 12, "r", 12), ("l", 8, "r", 8), ("l", 20, "r", 20)]),
    dict(id="cross_right_front", label="hands crossed in front of the chest, backs to the camera, right hand in front lying on the left",
         segment="cross", t_ms=92500, match="?", notes="",
         hands={"l": hand(OPEN, *palm((-0.85, -0.45, 0.05), (-0.4, 0.85, 0.0)), anchor=0, at=px(450, 360, 22.0)),
                "r": hand(OPEN, *palm((0.9, -0.38, 0.05), (0.35, 0.9, 0.0), "r"), anchor=9, rel="l", to=9, offset=(0, 0, 2.8))},
         contacts=[("r", 9, "l", 9)]),
    dict(id="cross_left_front", label="hands crossed in front of the chest, backs to the camera, left hand in front lying on the right",
         segment="cross", t_ms=96500, match="?", notes="",
         hands={"r": hand(OPEN, *palm((0.95, -0.28, 0.05), (0.25, 0.95, 0.0), "r"), anchor=0, at=px(215, 365, 22.0)),
                "l": hand(OPEN, *palm((-0.93, -0.33, 0.05), (-0.3, 0.93, 0.0)), anchor=9, rel="r", to=9, offset=(0, 0, 2.8))},
         contacts=[("l", 9, "r", 9)]),
    dict(id="occlude_right_front", label="right hand held in front of the left hand, backs to the camera, not touching",
         segment="occlude", t_ms=101000, match="?", notes="",
         hands={"r": hand(OPEN, *palm((1.0, -0.03, 0.0), (0.0, 1.0, 0.0), "r"), anchor=0, at=px(190, 350, 30.0)),
                "l": hand(OPEN, *palm((-0.8, 0.5, 0.1), (0.5, 0.8, 0.0)), anchor=0, at=px(445, 345, 22.0))}),
    dict(id="right_on_left_palm", label="right hand lying palm down across the upturned left palm", segment="occlude",
         t_ms=106000, match="?", notes="",
         hands={"l": hand(OPEN, d=(-0.45, -0.15, 0.88), n=(-0.35, 0.9, 0.0), anchor=0, at=px(400, 385, 24.0)),
                "r": hand(FLAT, d=(0.1, 1.0, 0.0), n=(0, 0, -1), anchor=9, rel="l", to=9, offset=(1.5, -1.0, 4.1), frame="hand")},
         contacts=[("r", 9, "l", 9), ("r", 0, "l", 17)]),
    dict(id="approach_far", label="index fingers pointing at each other, a hand's width apart", segment="approach",
         t_ms=108500, match="?", notes="",
         hands={"l": hand("point", *palm((-1.0, 0.08, 0.15), (0.1, 1.0, 0.0)), anchor=8, at=px(390, 290, 28.0)),
                "r": hand("point", *palm((1.0, 0.1, 0.15), (-0.1, 1.0, 0.0), "r"), anchor=8, at=px(275, 315, 28.0))}),
    dict(id="approach_touch", label="index fingertips touching, pointing at each other", segment="approach", t_ms=110500,
         match="?", notes="",
         hands={"l": hand("point", *palm((-1.0, 0.03, 0.15), (0.1, 1.0, 0.0)), anchor=8, at=px(354, 300, 28.0)),
                "r": hand("point", *palm((1.0, 0.1, 0.15), (-0.1, 1.0, 0.0), "r"), anchor=8, rel="l", to=8, offset=(-0.7, 0, 0))},
         contacts=[("r", 8, "l", 8)]),
    dict(id="shape_two_left", label="left hand up, palm to the camera: index and middle finger up (count 2)", segment="count",
         t_ms=13500, match="?", notes="",
         hands={"l": hand("peace", d=(0.05, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(470, 255, 25.0))}),
    dict(id="shape_fists", label="both hands up as fists, palms to the camera", segment="count", t_ms=27750, match="?", notes="",
         hands={"l": hand("fist", d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(455, 300, 25.0)),
                "r": hand("fist", d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(195, 310, 25.0))}),
    dict(id="shape_thumb_index", label="both hands up, palms to the camera: thumb and index finger out (count 2, thumb first)",
         segment="count", t_ms=29500, match="?", notes="",
         hands={"l": hand("count2_thumb", d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(465, 310, 25.0)),
                "r": hand("count2_thumb", d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(185, 320, 25.0))}),
]

# How well each render matches its source frame, by eye (2026-11-25), and what does not match.
REVIEW = {
    "palms_prayer": ("good", "Fingers, knuckle pads and palm heels meet. The thumb bases (thenar) overlap by about 1 cm: MHR's are rigid, real ones flatten."),
    "steeple_high": ("approx", "Order of the fingers and the apex match; the hands sit a little lower and flatter than in the frame. Thumbs are hidden in the frame and left untouched."),
    "steeple_index_lifted": ("approx", "As steeple_high with the index fingers lifted; how far they lift is a guess from one frame."),
    "steeple_low": ("approx", "Thumbs, index, middle and ring tips meet; the little fingers stay about 2 cm apart (they do not reach with this hand placement)."),
    "count_thumb": ("good", ""),
    "count_index": ("good", ""),
    "count_middle": ("good", ""),
    "count_ring": ("approx", "The left hand sits higher and its fingers point more level than in the frame."),
    "count_pinky": ("approx", "The left hand sits higher and its fingers point more level than in the frame."),
    "rub_right_forward": ("approx", "Source frame motion-blurred. The hands point less steeply down than in the frame: that angle needs the wrists bent back beyond 80 deg."),
    "rub_right_back": ("approx", "As rub_right_forward; the slide (2.5 cm each way) is estimated."),
    "clap_open": ("approx", "Source frame motion-blurred; the gap (10 cm) is estimated."),
    "clap_closed": ("approx", "Source frame motion-blurred. Thumb bases overlap by just under 1 cm as in palms_prayer."),
    "cross_right_front": ("approx", "The hands cross nearer the knuckles than in the frame, where they cross further out along the fingers and point more steeply down."),
    "cross_left_front": ("good", ""),
    "occlude_right_front": ("approx", "No contact: the right hand about 8 cm in front of the left. The depth between the hands is a guess."),
    "right_on_left_palm": ("approx", "The left palm is turned up only partly and its fingers point inward-forward, not at the camera: with the elbow at the side MHR's forearm cannot turn the palm fully up there (the solve stays 30+ deg short). Both hands sit lower than in the frame."),
    "approach_far": ("good", ""),
    "approach_touch": ("good", ""),
    "shape_two_left": ("approx", "The palm faces the camera about 30 deg less than asked (arm solve); the hand sits lower than in the frame."),
    "shape_fists": ("approx", "Left palm about 35 deg, right about 18 deg short of facing the camera (arm solve)."),
    "shape_thumb_index": ("approx", "Left palm about 34 deg, right about 15 deg short of facing the camera (arm solve)."),
}
for _p in POSES:
    _p["match"], _p["notes"] = REVIEW[_p["id"]]
