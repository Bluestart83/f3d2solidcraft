"""What a sketch's plane follows: the parameters and the body it stands on (`definitions.overlay`)."""

from __future__ import annotations

import math

from f3d2solidcraft.engine import CommandRefused, roll_back
from f3d2solidcraft.geometry import _cross
from f3d2solidcraft.mappers import Context
from f3d2solidcraft.mappers.params import embedded, named_length, negated
from f3d2solidcraft.model import Sketch, StandsOn, Vec3

# How small a share of a unit normal along an axis is none.
PLANE_DUST = 1e-12
# How near a vertex of the rebuilt body is the file's point, or lies in the file's plane, in mm.
VERTEX_DUST = 1e-5
# Where a level is measured from, in mm behind it: a dimension has no sign, so it is taken from far
# enough that what it stands for does not cross it when a parameter moves.
LEVEL_FROM = 1000.0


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
            moved.append(f"{level} - {LEVEL_FROM:.12g} mm")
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


def _level(ctx: Context, on: StandsOn) -> str | None:
    """The name of a parameter that measures where a body's face or edge is along a direction.

    A sketch of ours, square to the face, takes a vertex of it and dimensions its place along the
    normal; driven, the dimension is a read-only parameter that any later expression can use. One per
    place: two sketches on one face share it. None where the rebuilt bodies have no such vertex or
    the engine refuses one, and the plane then stays where it is.
    """
    from f3d2solidcraft.mappers.components import placed_point

    point = placed_point(ctx, on.point)
    tip = placed_point(ctx, tuple(p + n for p, n in zip(on.point, on.normal)))
    normal = tuple(t - p for t, p in zip(tip, point))
    height = sum(p * n for p, n in zip(point, normal))
    key = (*(round(n, 6) + 0.0 for n in normal), round(height, 5) + 0.0, *(() if on.whole else point))
    if key in ctx.levels:
        return ctx.levels[key]
    found = _vertex(ctx, point, normal, on.whole)
    if found is None:
        return None
    body, vertex = found
    name = f"level_{len(ctx.levels) + 1}"
    least = min(range(3), key=lambda i: abs(normal[i]))
    beside = _cross(normal, tuple(1.0 if i == least else 0.0 for i in range(3)))
    beside = [c / math.dist(beside, (0, 0, 0)) for c in beside]
    origin = [n * (height - LEVEL_FROM) for n in normal]
    dimension = {
        "entities": ["origin", {"vertex": list(vertex), "body": body}],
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
    ctx.levels[key] = name
    return name


def _vertex(ctx: Context, point, normal, whole: bool) -> tuple[str, list[float]] | None:
    """A rebuilt body's vertex at a point, or for a whole face one of an edge that lies in its plane."""

    def off(p) -> float:
        return abs(sum((a - b) * n for a, b, n in zip(p, point, normal)))

    live = set(ctx.engine.body_names())
    for name in dict.fromkeys(n for n in ctx.body_names.values() if n in live):
        for edge in ctx.engine.query("model.edges", {"body": name}).get("edges") or []:
            ends = [edge["start"], edge["end"]]
            if whole and all(off(p) <= VERTEX_DUST for p in (*ends, edge["mid"])):
                return name, ends[0]
            near = [p for p in ends if not whole and math.dist(p, point) <= VERTEX_DUST]
            if near:
                return name, near[0]
    return None
