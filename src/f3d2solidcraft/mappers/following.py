"""What a sketch's plane follows: the parameters and the body it stands on (`definitions.overlay`)."""

from __future__ import annotations

import math
import re

from f3d2solidcraft.engine import CommandRefused, roll_back
from f3d2solidcraft.geometry import _cross
from f3d2solidcraft.mappers import Context
from f3d2solidcraft.mappers.params import embedded, named_length, negated
from f3d2solidcraft.model import Sketch, StandsOn, Vec3

# How small a share of a unit normal along an axis is none.
PLANE_DUST = 1e-12
# How near a vertex of the rebuilt body is the file's point, or lies in the file's plane, in mm.
VERTEX_DUST = 1e-5
# How far behind the body a level is measured from, in sizes of the body: a dimension has no sign, so
# what it stands for must not cross the place it is taken from, however a parameter moves it.
LEVEL_SIZES = 100.0
# The features named in what the engine calls an edge, as `F5` in `F5:side:l7|F5:top`.
_MADE_BY = re.compile(r"\bF\d+\b")


def followed(ctx: Context, sketch: Sketch, plane: dict, normal: Vec3, warnings: list[str]) -> dict:
    """The sketch's plane with an origin that follows the parameters and the body its plane does.

    `sketch.create` keeps an origin written over parameters and moves the sketch with them. Fixed in
    space instead, a sketch drawn on a body's face is left behind when the body grows, and what it cuts
    then opens on nothing. The parameters are the ones Fusion states down to a plane that is fixed or a
    body's; the body's place is a driven dimension of a sketch of ours, whose name is a parameter
    (`_level`). A parameter the design has not, or has at another value, stays the number it is now.
    """
    moved = []  # expressions that come to zero now
    said = []
    for signed, now in sketch.lifted_by:
        name = signed.removeprefix("-")
        expression = named_length(ctx, name, now)
        if expression is None or signed != name:
            expression = named_length(ctx, name, -now)
            expression = negated(expression) if expression is not None else None
        if expression is not None:
            moved.append(f"{embedded(expression)} - {now:.12g} mm")
            said.append(name)
    if sketch.stands_on is not None:
        level = _level(ctx, sketch.stands_on)
        if level is not None:
            moved.append("{} - {:.12g} mm".format(*level))
            said.append("the body it stands on")
    if not moved:
        return plane
    raised = " + ".join(f"({m})" for m in moved)
    origin = [
        o if abs(n) <= PLANE_DUST else f"{o:.12g} mm + {n:.12g} * ({raised})"
        for o, n in zip(plane["origin"], normal)
    ]
    warnings.append(f"its plane follows {', '.join(said)}")
    return {**plane, "origin": origin}


def _level(ctx: Context, on: StandsOn) -> tuple[str, float] | None:
    """The name of a parameter that measures where a body's face or edge is along a direction, and what
    it reads now, in mm.

    A sketch of ours, square to the face, takes an edge of it (or a vertex where it has no straight
    one) and dimensions its place along the normal; driven, the dimension is a read-only parameter that
    any later expression can use. One per place: two sketches on one face share it. None where the
    rebuilt bodies have none or the engine refuses it, and the plane then stays where it is.
    """
    from f3d2solidcraft.mappers.components import placed_point

    point = placed_point(ctx, on.point)
    tip = placed_point(ctx, tuple(p + n for p, n in zip(on.point, on.normal)))
    normal = tuple(t - p for t, p in zip(tip, point))
    height = sum(p * n for p, n in zip(point, normal))
    key = (
        on.body,
        *(round(n, 6) + 0.0 for n in normal),
        round(height, 5) + 0.0,
        *(() if on.whole else point),
    )
    if key in ctx.levels:
        return ctx.levels[key]
    found = _mark(ctx, point, normal, on)
    if found is None:
        return None
    body, pick, beside = found
    name = f"level_{len(ctx.levels) + 1}"
    (box,) = (b["bbox"] for b in ctx.engine.body_readings([body]))
    # A power of ten, for the expression to read well.
    behind = 10.0 ** math.ceil(math.log10(LEVEL_SIZES * math.dist(box["min"], box["max"])))
    origin = [n * (height - behind) for n in normal]
    dimension = {
        "entities": ["origin", {**pick, "body": body}],
        "type": "horizontal",
        "driven": True,
        "name": name,
    }
    depth, timeline = ctx.engine.undo_depth(), ctx.engine.timeline_ids()
    try:
        plane = {"origin": origin, "x_dir": list(normal), "y_dir": beside}
        ctx.engine.execute("sketch.create", {"plane": plane, "name": f"Level {len(ctx.levels) + 1}"})
        ctx.engine.execute("sketch.dimension", dimension)
        ctx.engine.execute("sketch.finish", {})
        ctx.engine.execute(
            "browser.visibility", {"visible": False, "items": [f"Level {len(ctx.levels) + 1}"]}
        )
    except CommandRefused:
        roll_back(ctx.engine, depth, timeline)
        return None
    ctx.levels[key] = name, behind
    return ctx.levels[key]


def _mark(ctx: Context, point, normal, on: StandsOn) -> tuple[str, dict, list[float]] | None:
    """What of a rebuilt body tells a place, how to pick it and the way it runs across the normal.

    A straight edge in the plane, or a vertex there where it has none, as a round face: any of a whole
    face, else one at the point. Of several, the one the fewest features made, then the shortest name:
    the engine finds again what one feature made whatever the others become.
    """

    def off(p) -> float:
        return abs(sum((a - b) * n for a, b, n in zip(p, point, normal)))

    def rank(edge) -> tuple[int, int]:
        name = str(edge.get("name"))
        return len(set(_MADE_BY.findall(name))), len(name)

    live = set(ctx.engine.body_names())
    its = ctx.body_names.get(on.body)
    straight, ends = [], []
    for body in [its] if its in live else dict.fromkeys(n for n in ctx.body_names.values() if n in live):
        for edge in ctx.engine.query("model.edges", {"body": body}).get("edges") or []:
            a, b, mid = edge["start"], edge["end"], edge["mid"]
            here = [p for p in (a, b) if on.whole or math.dist(p, point) <= VERTEX_DUST]
            if not here or off(here[0]) > VERTEX_DUST:
                continue
            flat = max(off(a), off(b), off(mid)) <= VERTEX_DUST
            middle = [(p + q) / 2 for p, q in zip(a, b)]
            if flat and math.dist(a, b) > VERTEX_DUST and math.dist(middle, mid) <= VERTEX_DUST:
                straight.append((rank(edge), body, edge))
            if flat or not on.whole:
                ends += [(rank(edge), body, p) for p in here]
    if straight:
        _, body, edge = min(straight, key=lambda s: s[0])
        length = math.dist(edge["start"], edge["end"])
        return body, {"edge": edge["mid"]}, [(q - p) / length for p, q in zip(edge["start"], edge["end"])]
    if not ends:
        return None
    least = min(range(3), key=lambda i: abs(normal[i]))
    beside = _cross(normal, tuple(1.0 if i == least else 0.0 for i in range(3)))
    _, body, vertex = min(ends, key=lambda e: e[0])
    return body, {"vertex": list(vertex)}, [c / math.dist(beside, (0, 0, 0)) for c in beside]
