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


# Thumbs: tip targets in the hand frame (cm: along the hand, toward the thumb side, toward the palm side), reached
# by `keyposes.Author.solve_thumb`, which moves the thumb at its base joint (carpometacarpal: thumb0_ry palmar
# abduction, thumb0_rz radial abduction / folding across the palm; thumb1 = the same joint's flexion) and keeps
# the outer joints (thumb2 = MCP, thumb3 = IP) slightly flexed, never bent back. (Owner, 2026-11-25: thumbs bent at
# the wrong joint: `motion`'s thumb solve had reached "thumb out" by bending MCP and IP back to their limits with
# the base still. MHR's zero pose has the thumb opposed, 6 cm in front of the palm.)
T_REST = ("target", 9.5, 6.5, 3.0)  # relaxed, a little in front of the palm
T_OUT = ("target", 5.5, 10.0, 1.0)  # standing out from the hand in the palm plane, at right angles to the fingers
T_UP = ("target", 8.5, 8.0, 1.0)  # out from the hand at about 45 deg, in the palm plane
T_ALONG = ("target", 11.0, 5.0, 0.2)  # beside the index finger, in the palm plane
T_HOOK = ("target", 8.0, 2.0, 7.0)  # in front of the palm, hooking over what the palm lies on
T_TUCK = ("target", 9.0, 3.0, 6.0)  # in front of the palm toward the other thumb (steeple)

_TOGETHER = dict(index=(0.0, 0.04, 0.03), middle=(0.03, 0.04, 0.03), ring=(0.02, 0.04, 0.03), pinky=(0.03, 0.04, 0.03),
                 spread=(-0.09, 0.0, 0.09, 0.2))
# flat hand, fingers together, thumb beside the index finger
# (MHR's rest hand is arched across: index, ring and little finger are bent back a little so all tips lie level)
FLAT = fingers(index=(-0.07, 0, 0), middle=(0.02, 0, 0), ring=(-0.02, 0, 0), pinky=(0.0, 0, 0),
               spread=(-0.05, 0.0, 0.06, 0.14), thumb=T_ALONG)
# the same with the thumb standing up (rubbing, clapping)
FLAT_THUMB_UP = fingers(index=(-0.07, 0, 0), middle=(0.02, 0, 0), ring=(-0.02, 0, 0), pinky=(0.0, 0, 0),
                        spread=(-0.05, 0.0, 0.06, 0.14), thumb=T_OUT)
# open hand, fingers straight and a little apart, thumb relaxed
OPEN = fingers(index=(0.03, 0.05, 0.03), middle=(0.03, 0.05, 0.03), ring=(0.03, 0.05, 0.03), pinky=(0.03, 0.05, 0.03),
               spread=(0.1, 0.03, -0.05, -0.15), thumb=T_REST)
# open hand, fingers fanned out, thumb out to the side
SPLAY = fingers(index=(0.0, 0.02, 0.02), middle=(0.0, 0.02, 0.02), ring=(0.0, 0.02, 0.02), pinky=(0.0, 0.02, 0.02),
                spread=(0.28, 0.08, -0.12, -0.35), thumb=T_OUT)
# steeple base: spread hand, fingers nearly straight (the construction bends them), thumb toward the other thumb
STEEPLE = fingers(index=(0.03, 0.08, 0.06), middle=(0.03, 0.08, 0.06), ring=(0.03, 0.08, 0.06), pinky=(0.03, 0.08, 0.06),
                  spread=(0.2, 0.05, -0.12, -0.5), thumb=T_TUCK)
STEEPLE_LOW = fingers(index=(0.03, 0.08, 0.06), middle=(0.03, 0.08, 0.06), ring=(0.03, 0.08, 0.06), pinky=(0.03, 0.08, 0.06),
                      spread=(-0.3, -0.3, -0.25, -0.1), thumb=T_OUT)
# fingers together, thumb up and away from the hand / beside the index finger
CLOSED = fingers(thumb=T_UP, **_TOGETHER)
CLOSED_THUMB_IN = fingers(thumb=T_ALONG, **_TOGETHER)
CLOSED_THUMB_OUT = fingers(thumb=T_OUT, **_TOGETHER)
CLOSED_LOOSE = fingers(index=(0.03, 0.05, 0.03), middle=(0.03, 0.05, 0.03), ring=(0.03, 0.05, 0.03), pinky=(0.03, 0.05, 0.03),
                       spread=(0.06, 0.02, -0.03, -0.1), thumb=T_OUT)
# crossed hands: the front hand's thumb hooks back behind the other hand, the back hand's thumb stands up in front
HOOK_BACK = fingers(thumb=T_HOOK, **_TOGETHER)
THUMB_FRONT = fingers(thumb=T_UP, **_TOGETHER)
# lying on the other palm: fingers together, thumb lifted off the hand below
ON_PALM = fingers(thumb=T_OUT, **_TOGETHER)
# fist: fingers curled; the thumb folded across the front of the index and middle fingers (base joint folds it over
# the palm, MCP and IP flexed to wrap: here the outer joints do bend, as in a real fist)
FIST = fingers(index=(0.85, 0.95, 0.6), middle=(0.85, 0.95, 0.6), ring=(0.85, 0.95, 0.6), pinky=(0.85, 0.95, 0.6),
               thumb=(-0.5, 0.0, 0.0, 0.2, 0.9, 0.9, 0.7))
# index and middle finger up and apart, the others curled, the thumb folded over the ring finger
TWO = fingers(index=(0.02, 0.03, 0.03), middle=(0.02, 0.03, 0.03), ring=(0.85, 0.95, 0.6), pinky=(0.85, 0.95, 0.6),
              spread=(0.2, -0.1, 0.0, 0.0), thumb=(-0.5, -0.1, 0.0, 0.3, 0.6, 0.9, 0.8))
ELBOW = {"l": (32.0, -28.0, 6.0), "r": (-32.0, -28.0, 6.0)}  # elbows out to the sides, as in the frames
ELBOW_WIDE = {"l": (40.0, -23.0, 2.0), "r": (-40.0, -23.0, 2.0)}  # raised hands: elbows well away from the body
TIPS5 = ("thumb", "index", "middle", "ring", "pinky")


def sym(f, d, n, anchor, at, gap, elbow=None):
    """Both hands as mirror images across the body's midplane direction (lat): the left hand along d with palm
    normal n, point `anchor` at `at`; the right hand's same point `gap` cm to the person's right."""
    dl, nl = d, n
    return {"l": hand(f, dl, nl, anchor=anchor, at=at, elbow=elbow),
            "r": hand(f, mir(dl), mir(nl), anchor=anchor, rel="l", offset=(-gap, 0, 0), elbow=mir(elbow) if elbow else None)}


def both(fs, dist):
    """Touch entries for the same fingers of both hands meeting tip to tip."""
    tip = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
    return [(a, f, b, tip[f], dist) for f in fs for a, b in (("l", "r"), ("r", "l"))]


def tips(fs):
    tip = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
    return [("l", tip[f], "r", tip[f]) for f in fs]


def count(pid, t_ms, finger, k, wrist, d, tip_from, label_n, rd=(1.0, 0.12, 0.25), crop=(330, 280, 420)):
    """Count-on-hand: the right index fingertip on the left hand's finger `finger` (tip point k); the left hand
    open, its palm to the body, wrist at `wrist`, along d; the right index tip sits `tip_from` (cm, body frame)
    from the touched tip."""
    return dict(id=pid, label=f"right index fingertip on the left {finger} tip (count {label_n} on the open left hand)",
                segment="count-on-hand", t_ms=t_ms, crop=crop,
                hands={"l": hand(SPLAY, *palm(d, (-0.45, 0.85, 0.1)), anchor=0, at=wrist),
                       "r": hand("point", *palm(rd, (-0.1, 1.0, 0.0), "r"), anchor=8, rel="l", to=k, offset=tip_from)},
                contacts=[("r", 8, "l", k)])


POSES = [
    dict(id="palms_prayer", label="palms pressed together, fingers up (prayer)", segment="palms-together", t_ms=63000, crop=(320, 320, 300),
         hands={"l": hand(FLAT, d=(0.03, 1.0, 0.3), n=(-1, 0, 0), anchor=9, at=px(322, 305, 26.0)),
                "r": hand(FLAT, *toward(14), anchor=12, rel="l", to=12, offset=(0, 0, 1.6), frame="hand")},
         contacts=[("l", 9, "r", 9), ("l", 12, "r", 12), ("l", 8, "r", 8), ("l", 16, "r", 16), ("l", 20, "r", 20),
                   ("l", 17, "r", 17), ("l", 1, "r", 1)]),
    dict(id="steeple_high", label="steeple: spread hands pressed flat, roots pulled apart, all fingertips together; index fingers on top",
         segment="fingertips", t_ms=66500, crop=(325, 275, 300),
         steeple=dict(base=STEEPLE, u=(0, 0.15, 1.0), tilt=78, yaw=29, curl=0.0, anchor="index", at=px(333, 213, 24.0)),
         contacts=tips(TIPS5)),
    dict(id="steeple_index_lifted", label="steeple with the index fingers released and lifted apart (index tap, open phase)",
         segment="fingertips", t_ms=67170, crop=(325, 285, 300),
         steeple=dict(base=STEEPLE, u=(0, 0.15, 1.0), tilt=78, yaw=29, curl=0.0, anchor="middle", at=px(340, 259, 24.0),
                      release={"index": ((-0.2, 0.05, 0.03), 0.42)}),
         contacts=tips(("thumb", "middle", "ring", "pinky"))),
    dict(id="steeple_low", label="steeple held low: fingers bent down and inward, thumbs meeting on top (diamond)",
         segment="fingertips", t_ms=70000, crop=(315, 385, 300),
         steeple=dict(base=STEEPLE_LOW, u=(0, 0.5, 0.85), tilt=55, yaw=-10, curl=0.15, anchor="index", at=px(324, 384, 31.0), elbow=ELBOW["l"]),
         contacts=tips(TIPS5)),
    count("count_thumb", 76750, "thumb", 4, px(500, 290, 28.0), (-0.6, -0.75, 0.2), (-0.45, -0.25, 0.25), 1),
    count("count_index", 79000, "index", 8, px(510, 300, 28.0), (-0.82, -0.42, 0.35), (-0.5, 0.0, 0.25), 2),
    count("count_middle", 80250, "middle", 12, px(505, 295, 28.0), (-0.82, -0.42, 0.35), (-0.5, 0.0, 0.25), 3),
    count("count_ring", 81500, "ring", 16, px(465, 275, 28.0), (-0.9, -0.12, 0.42), (-0.5, -0.1, 0.25), 4, rd=(1.0, 0.2, 0.25)),
    count("count_pinky", 82750, "pinky", 20, px(460, 250, 28.0), (-0.9, -0.05, 0.42), (-0.4, -0.3, 0.25), 5, rd=(1.0, 0.3, 0.25)),
    dict(id="rub_right_forward", seed="palms_prayer", label="flat hands in a V at the midline, fingertips on fingertips, thumbs up; right hand slid forward (rubbing)", segment="rub-clap", t_ms=84000, crop=(320, 395, 300),
         steeple=dict(base=FLAT_THUMB_UP, u=(0, -0.55, 0.83), tilt=14, curl=0.0, anchor="middle", at=(0.0, px(335, 450, 36.0)[1], 36.0),
                      free=("thumb",), elbow=ELBOW["l"], delta=0.7, slide=3.0),
         contacts=[("l", 12, "r", 11)]),
    dict(id="rub_right_back", seed="palms_prayer", label="flat hands in a V at the midline, fingertips on fingertips, thumbs up; right hand slid back (rubbing)", segment="rub-clap", t_ms=84750, crop=(320, 395, 300),
         steeple=dict(base=FLAT_THUMB_UP, u=(0, -0.55, 0.83), tilt=14, curl=0.0, anchor="middle", at=(0.0, px(335, 450, 36.0)[1], 36.0),
                      free=("thumb",), elbow=ELBOW["l"], delta=0.7, slide=-3.0),
         contacts=[("l", 11, "r", 12)]),
    dict(id="clap_open", seed="palms_prayer", label="flat hands in a V at the midline, a hand's width apart, thumbs up (clap, open phase)", segment="rub-clap", t_ms=85750, crop=(320, 395, 300),
         steeple=dict(base=FLAT_THUMB_UP, u=(0, -0.55, 0.83), tilt=14, curl=0.0, anchor="middle", at=(0.0, px(335, 450, 36.0)[1], 36.0),
                      free=("thumb",), elbow=ELBOW["l"], delta=0.7, apart=7.0),
         contacts=[]),
    dict(id="clap_closed", seed="palms_prayer", label="flat hands in a V at the midline, fingertips on fingertips, thumbs up (clap, contact)", segment="rub-clap", t_ms=88000, crop=(320, 395, 300),
         steeple=dict(base=FLAT_THUMB_UP, u=(0, -0.55, 0.83), tilt=14, curl=0.0, anchor="middle", at=(0.0, px(335, 450, 36.0)[1], 36.0),
                      free=("thumb",), elbow=ELBOW["l"], delta=0.7),
         contacts=tips(("index", "middle", "ring", "pinky"))),
    dict(id="cross_right_front", label="hands crossed in front of the chest, backs to the camera, right hand in front, thumbs hooked",
         segment="cross", t_ms=92500, crop=(320, 400, 300),
         hands={"l": hand(THUMB_FRONT, *palm((-0.8, -0.58, 0.05), (-0.55, 0.8, 0.0)), anchor=0, at=px(430, 345, 29.0)),
                "r": hand(HOOK_BACK, *palm((0.9, -0.42, 0.05), (0.4, 0.9, 0.0), "r"), anchor=5, rel="l", to=5, offset=(1.5, -0.5, 2.6))},
         contacts=[("r", 5, "l", 5), ("r", 4, "l", 5), ("l", 4, "r", 5)]),
    dict(id="cross_left_front", label="hands crossed in front of the chest, backs to the camera, left hand in front, thumbs hooked",
         segment="cross", t_ms=96500, crop=(315, 375, 300),
         hands={"r": hand(THUMB_FRONT, *palm((0.95, -0.28, 0.05), (0.25, 0.95, 0.0), "r"), anchor=0, at=px(205, 350, 29.0)),
                "l": hand(HOOK_BACK, *palm((-0.85, -0.5, 0.05), (-0.5, 0.85, 0.0)), anchor=5, rel="r", to=5, offset=(-1.5, -0.5, 2.6))},
         contacts=[("l", 5, "r", 5), ("l", 4, "r", 5), ("r", 4, "l", 5)]),
    dict(id="occlude_right_front", label="right hand held in front of the left hand, backs to the camera, not touching",
         segment="occlude", t_ms=101000, crop=(315, 340, 340),
         hands={"r": hand(CLOSED, *palm((1.0, -0.03, 0.0), (0.0, 1.0, 0.0), "r"), anchor=0, at=px(190, 350, 30.0)),
                "l": hand(CLOSED_THUMB_IN, *palm((-0.82, 0.57, 0.1), (0.57, 0.82, 0.0)), anchor=0, at=px(432, 362, 23.0))}),
    dict(id="right_on_left_palm", label="right hand lying palm down across the heel of the upturned left palm", segment="occlude",
         t_ms=106000, crop=(360, 385, 300),
         hands={"l": hand(CLOSED_THUMB_OUT, d=(0.15, -0.45, 0.88), n=(-0.25, 0.85, 0.45), anchor=0, at=px(405, 372, 26.0), elbow=ELBOW["l"]),
                "r": hand(CLOSED, d=(0.1, 1.0, 0.0), n=(0, 0, -1), anchor=10, rel="l", to=0, offset=(3.5, 0.0, 4.4), frame="hand")},
         contacts=[("r", 10, "l", 0), ("r", 9, "l", 17)]),
    dict(id="approach_far", label="index fingers pointing at each other, a hand's width apart", segment="approach",
         t_ms=108500, crop=(330, 310, 440),
         hands={"l": hand("point", *palm((-1.0, 0.08, 0.15), (0.1, 1.0, 0.0)), anchor=8, at=px(390, 290, 28.0)),
                "r": hand("point", *palm((1.0, 0.1, 0.15), (-0.1, 1.0, 0.0), "r"), anchor=8, at=px(275, 315, 28.0))}),
    dict(id="approach_touch", label="index fingertips touching, pointing at each other", segment="approach", t_ms=110500, crop=(330, 310, 440),
         hands={"l": hand("point", *palm((-1.0, 0.03, 0.15), (0.1, 1.0, 0.0)), anchor=8, at=px(354, 300, 28.0)),
                "r": hand("point", *palm((1.0, 0.1, 0.15), (-0.1, 1.0, 0.0), "r"), anchor=8, rel="l", to=8, offset=(-0.7, 0, 0))},
         contacts=[("r", 8, "l", 8)]),
    dict(id="shape_two_left", label="left hand up, palm to the camera: index and middle finger up (count 2)", segment="count",
         t_ms=13500, crop=(455, 235, 300),
         hands={"l": hand(TWO, d=(0.05, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(472, 263, 15.0), elbow=ELBOW_WIDE["l"])}),
    dict(id="shape_fists", label="both hands up as fists, palms to the camera", segment="count", t_ms=27750, crop=(325, 300, 440),
         hands={"l": hand(FIST, d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(455, 300, 25.0), elbow=ELBOW_WIDE["l"]),
                "r": hand(FIST, d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(195, 310, 25.0), elbow=ELBOW_WIDE["r"])}),
    dict(id="shape_thumb_index", label="both hands up, palms to the camera: thumb and index finger out (count 2, thumb first)",
         segment="count", t_ms=29500, crop=(325, 290, 440),
         hands={"l": hand("count2_thumb", d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(465, 310, 25.0), elbow=ELBOW_WIDE["l"]),
                "r": hand("count2_thumb", d=(0.0, 1.0, 0.2), n=(0, 0, 1), anchor=0, at=px(185, 320, 25.0), elbow=ELBOW_WIDE["r"])}),
]

# What was authored and changed (2026-11-25, second correction pass). Not graded here: a separate reviewer grades
# the close-ups (data/m4/keyposes/review/closeups/<id>.png) against the frames.
NOTES = {
    "palms_prayer": "Pass 2: thumbs beside the index fingers from the base joint; fingers closed; hands more upright.",
    "steeple_high": "Pass 2: built by the steeple construction (flat spread hands, roots pulled apart: tilt 78, yaw 29 deg; index to little finger tips meet; the thumbs end 2 cm apart).",
    "steeple_index_lifted": "Pass 2: steeple_high's construction, then the index fingers released and lifted apart.",
    "steeple_low": "Pass 2: steeple construction (tilt 55, yaw -10 deg, fingers a little curled, less spread), held low and forward of the belly; little fingers meet.",
    "count_thumb": "Pass 2: thumbs re-solved from the base joint only.",
    "count_index": "Pass 2: thumbs re-solved from the base joint; left hand levelled (fixed-crop check).",
    "count_middle": "Pass 2: thumbs re-solved from the base joint; left hand levelled (fixed-crop check).",
    "count_ring": "Pass 2: thumbs re-solved from the base joint; left hand turned more toward the camera (fixed-crop check).",
    "count_pinky": "Pass 2: thumbs re-solved from the base joint; left hand turned more toward the camera (fixed-crop check).",
    "rub_right_forward": "Pass 2: mirror-symmetric V at the midline (construction, tilt 14 deg), elbows mirrored, thumbs up from the base joint; right hand slid 3 cm forward.",
    "rub_right_back": "Pass 2: as rub_right_forward, right hand slid 3 cm back.",
    "clap_open": "Pass 2: clap_closed's hands moved 7 cm apart, mirror-symmetric.",
    "clap_closed": "Pass 2: mirror-symmetric V at the midline (construction, tilt 14 deg), fingertips on fingertips, elbows mirrored, thumbs up.",
    "cross_right_front": "Pass 2: crossing at the thumb webs, front thumb hooked behind the other hand, back thumb up in front; nearer the camera; fingers closed.",
    "cross_left_front": "Pass 2: as cross_right_front, mirrored roles; front hand steeper.",
    "occlude_right_front": "Pass 2: fingers closed; left thumb beside the index finger, right thumb up; left hand moved to overlap as in the frame.",
    "right_on_left_palm": "Pass 2: left palm up with the fingers toward the camera (palm direction 21 deg short: forearm twist limit); right hand across its heel; fingers closed.",
    "approach_far": "Pass 2: thumbs re-solved from the base joint only.",
    "approach_touch": "Pass 2: thumbs re-solved from the base joint only.",
    "shape_two_left": "Pass 2: thumb folded in over the curled fingers (base joint, MCP and IP flexed); hand moved back to the frame's size. Palm 25 deg short of facing the camera: MHR's forearm twist is at its limit (1.0).",
    "shape_fists": "Pass 2: thumbs folded in beside the index finger (base joint, MCP and IP flexed); in the frame they lie across the fingers. Palms 17-34 deg short of facing the camera: forearm twist at its limit.",
    "shape_thumb_index": "Pass 2: thumbs out from the base joint. Palms 15-33 deg short of facing the camera: forearm twist at its limit.",
}
for _p in POSES:
    _p["match"], _p["notes"] = "", NOTES.get(_p["id"], "")
