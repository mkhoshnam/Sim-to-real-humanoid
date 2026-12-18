"""Step 25 layouts for the paired shape scenes. 'edge' is q16/challenges.pair unchanged (right-hand candidate on the
head camera's right image edge, Step 24). 'fixed' moves the right-hand candidate and the plate inward so that both
candidates are fully in view at every start pose; the random draws happen in the same order, so everything else
(colours, which object is where, instruction order, x positions) is identical for the same seed.

Step 24 measured the right image edge at object height at y = -0.29 to -0.35 m for x = 0.31 (worst start pose -0.29).
With an object half-width up to 0.032 m and a 0.03 m margin the right candidate goes to y in [-0.25, -0.225];
the plate (half 0.06 m) to y in [-0.095, -0.075], leaving >= 0.02 m clearance to both objects even when rotated.
All positions stay inside v17b's training ranges (cube_y and plate_y [-0.38, 0.10]).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "q16"))
import challenges  # noqa: E402

RIGHT_Y = {"edge": (-.375, -.35), "fixed": (-.25, -.225)}
PLATE_Y = {"edge": (-.15, -.13), "fixed": (-.095, -.075)}


def pair(i, kind, mirror, repeat, rnd, obj_variant, variants, hues, hsv, layout="edge"):
    if layout == "edge":
        return challenges.pair(i, kind, mirror, repeat, rnd, obj_variant, variants, hues, hsv)
    assert kind == "shape" and layout == "fixed"
    colours = rnd.sample(list(hues), 3)
    objects, plates = [], []
    for k in range(2):
        shape, dims = variants[obj_variant(k, i)]
        c = colours[0]
        h = hues[c]
        objects.append(dict(slot=k, kind=shape, dims=dims, colour=c, hue=h,
                            rgb=hsv(h, .85, .8), half_h=dims[-1] / 2, coloured=True))
    c = colours[2]
    plates.append(dict(slot=0, half=.06, colour=c, hue=hues[c], rgb=hsv(hues[c], .85, .8)))
    # same draw order as challenges.pair: right slot x, y, left slot x, y, plate x, y
    ry = RIGHT_Y[layout]
    loc = [(rnd.uniform(.31, .44), _remap(rnd.uniform(-.375, -.35), RIGHT_Y["edge"], ry)),
           (rnd.uniform(.31, .44), rnd.uniform(.07, .095))]
    if mirror:
        loc.reverse()
    pos = {'o0': loc[0], 'o1': loc[1], 'p0': (rnd.uniform(.31, .44), _remap(rnd.uniform(-.15, -.13), PLATE_Y["edge"], PLATE_Y[layout]))}
    first = rnd.randrange(2)
    rows = []
    for j in range(2):
        pick = first if repeat or not j else 1 - first
        o = objects[pick]
        text = f"put the {o['colour']} {o['kind']} on the {plates[0]['colour']} plate"
        rows.append(dict(env=i + j, objects=objects, plates=plates, target=pick, target_plate=0,
                         instruction=text, pos=pos, layout_ok=True, n_dropped=0,
                         pair=dict(id=i // 2, swap='object'), layout=layout))
    return rows


def _remap(v, src, dst):
    """Same random number, linearly mapped from the edge range to the new range (keeps the draw sequence)."""
    return dst[0] + (v - src[0]) * (dst[1] - dst[0]) / (src[1] - src[0])
