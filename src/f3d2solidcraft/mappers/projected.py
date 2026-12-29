"""Curves a sketch projects from the design, linked to their source as they are in Fusion."""

from __future__ import annotations

import math
from typing import NamedTuple

from f3d2solidcraft.engine import CommandRefused
from f3d2solidcraft.geometry import _cross, _uv
from f3d2solidcraft.mappers import Context
from f3d2solidcraft.model import Frame, SketchEntity, Vec3

# How near a source's projection must come to the curve the file has solved, in mm. Measured on 0.77.0,
# the engine joins what is drawn onto a projected end up to 1e-7 mm away, and not at 1e-6: a source any
# farther would leave the rest of the sketch unattached.
SOURCE_TOLERANCE = 1e-7
# How far from the length of its circle a closed edge may be and still be one, as a share.
_ROUND = 1e-6
# How far from 1 the cosine between two normals may be and the planes still be parallel: rounding, as a
# point a metre along is then a thousandth of a millimetre off.
_PARALLEL = 1e-12

_Flat = tuple[float, float]


class _Marks(NamedTuple):
    """What tells a curve apart: a line's or an arc's ends and middle, or a circle's centre and radius."""

    ends: tuple[_Flat, _Flat] | None
    middle: _Flat
    radius: float = 0.0


class _Source(NamedTuple):
    height: float  # how far it lies from the sketch's plane
    marks: _Marks
    ref: dict  # as `sketch.project` names it
    at: tuple = ()  # an edge's ends, in the design's coordinates


class _Plane:
    """A sketch's plane, as the way into its coordinates and out of them."""

    def __init__(self, frame: Frame) -> None:
        self.origin, self.x, self.z = frame.origin, frame.u_axis, frame.normal
        self.y = _cross(frame.normal, frame.u_axis)

    def flat(self, p) -> _Flat:
        d = [a - b for a, b in zip(p, self.origin)]
        return sum(a * b for a, b in zip(d, self.x)), sum(a * b for a, b in zip(d, self.y))

    def height(self, p) -> float:
        return abs(sum((a - b) * n for a, b, n in zip(p, self.origin, self.z)))

    def space(self, p: _Flat) -> Vec3:
        return tuple(o + p[0] * x + p[1] * y for o, x, y in zip(self.origin, self.x, self.y))


def link_projected(
    ctx: Context, sketch_id: str, frame: Frame, entities: list[SketchEntity]
) -> dict[str, str]:
    """Project into the open sketch the sources of these curves; the file's id to the engine's curve.

    The file says that a curve is projected, rarely from what, so the source is found where it has to
    be: an edge of a rebuilt body, or a curve of an earlier sketch, whose projection on the plane is
    that very curve. Linked, the curve follows its source when a parameter moves it. Of several one
    above the other the file does not say which: the nearest to the plane is taken, and that is said. One
    with no source found is left to the caller, who draws it where the file has it.
    """
    wanted = [(e, marks) for e in entities if (marks := _marks(e)) is not None]
    if not wanted:
        return {}, []
    plane = _Plane(frame)
    sources = _edges(ctx, plane) + _curves(ctx, plane, sketch_id)
    linked: dict[str, str] = {}
    chosen: list[str] = []
    for e, marks in wanted:
        near = [s for s in sources if _same(marks, s.marks)]
        if not near:
            continue
        ref = min(near, key=lambda s: s.height).ref
        try:
            made = ctx.engine.execute("sketch.project", {"refs": [ref], "construction": e.construction})
        except CommandRefused:
            continue
        curves = made["created"]["curves"]
        if len(curves) == 1 and curves[0] not in linked.values():
            linked[e.id] = curves[0]
            if max(s.height for s in near) - min(s.height for s in near) > SOURCE_TOLERANCE:
                chosen.append(curves[0])
        else:
            ctx.engine.undo()
    said = (
        f"{len(chosen)} projected curve(s) ({', '.join(chosen)}) have several sources one above the other, "
        "which the file does not tell apart: linked to the nearest to the plane"
    )
    return linked, [said] if chosen else []


def link_point(ctx: Context, frame: Frame, at: _Flat) -> str | None:
    """Project into the open sketch the vertex of a rebuilt body that is this point, or None."""
    plane = _Plane(frame)
    seen = [
        (plane.height(p), p, s.ref["body"])
        for s in _edges(ctx, plane)
        for p in s.at
        if math.dist(plane.flat(p), at) <= SOURCE_TOLERANCE
    ]
    if not seen:
        return None
    _, vertex, body = min(seen, key=lambda v: v[0])
    try:
        made = ctx.engine.execute("sketch.project", {"refs": [{"vertex": vertex, "body": body}]})
    except CommandRefused:
        return None
    points = made["created"]["points"]
    if len(points) == 1:
        return points[0]
    ctx.engine.undo()
    return None


def _edges(ctx: Context, plane: _Plane) -> list[_Source]:
    """The edges of the bodies rebuilt so far, seen on the plane."""
    live = set(ctx.engine.body_names())
    rebuilt = dict.fromkeys(n for n in (*ctx.body_names.values(), *ctx.orphan_bodies) if n in live)
    out = []
    for body in rebuilt:
        for edge in ctx.engine.query("model.edges", {"body": body}).get("edges") or []:
            start, end, middle = edge["start"], edge["end"], edge["mid"]
            flat = [plane.flat(p) for p in (start, end, middle)]
            if math.dist(start, end) > SOURCE_TOLERANCE:
                marks = _Marks((flat[0], flat[1]), flat[2])
            else:
                # Closed: a circle square to the plane's normal, or an outline not looked for. Its middle
                # is across from its start.
                radius = math.dist(start, middle) / 2
                level = abs(plane.height(start) - plane.height(middle)) <= SOURCE_TOLERANCE
                if not level or abs(edge["length"] - 2 * math.pi * radius) > _ROUND * edge["length"]:
                    continue
                marks = _Marks(None, tuple((a + b) / 2 for a, b in zip(flat[0], flat[2])), radius)
            out.append(_Source(plane.height(middle), marks, {"edge": middle, "body": body}, (start, end)))
    return out


def _curves(ctx: Context, plane: _Plane, sketch_id: str) -> list[_Source]:
    """The curves of the sketches drawn so far whose plane is parallel to this one."""
    from f3d2solidcraft.mappers.components import holder_of, placed_frame

    out = []
    for sid, name in ctx.sketch_names.items():
        sketch = ctx.design.sketches.get(sid)
        if sid == sketch_id or sketch is None or sketch.frame is None:
            continue
        holder = holder_of(ctx, sid)
        other = _Plane(placed_frame(ctx, holder, sketch.frame) if holder is not None else sketch.frame)
        if 1 - abs(sum(a * b for a, b in zip(plane.z, other.z))) > _PARALLEL:
            continue
        for e in sketch.entities:
            drawn, marks = ctx.curve_ids.get(e.id, ()), _marks(e)
            if marks is None or len(drawn) != 1:
                continue

            def seen(p: _Flat, other=other) -> _Flat:
                return plane.flat(other.space(p))

            ends = tuple(seen(p) for p in marks.ends) if marks.ends else None
            there = _Marks(ends, seen(marks.middle), marks.radius)
            out.append(_Source(plane.height(other.origin), there, {"sketch": name, "curve": drawn[0]}))
    return out


def _marks(e: SketchEntity) -> _Marks | None:
    """What tells this curve apart, or None for a kind that is not looked for."""
    g = e.geometry
    if e.kind == "line":
        a, b = _uv(g["start"]), _uv(g["end"])
        return _Marks((a, b), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    if e.kind == "circle":
        return _Marks(None, _uv(g["center"]), float(g["radius"]))
    if e.kind == "arc":
        (cx, cy), r = _uv(g["center"]), float(g["radius"])
        first, last = float(g["start_angle"]), float(g["end_angle"])
        last += 2 * math.pi if last < first else 0.0
        a, b, m = ((cx + r * math.cos(t), cy + r * math.sin(t)) for t in (first, last, (first + last) / 2))
        return _Marks((a, b), m)
    return None


def _same(a: _Marks, b: _Marks) -> bool:
    def near(p: _Flat, q: _Flat) -> bool:
        return math.dist(p, q) <= SOURCE_TOLERANCE

    if (a.ends is None) != (b.ends is None) or not near(a.middle, b.middle):
        return False
    if a.ends is None or b.ends is None:
        return abs(a.radius - b.radius) <= SOURCE_TOLERANCE
    (a0, a1), (b0, b1) = a.ends, b.ends
    return (near(a0, b0) and near(a1, b1)) or (near(a0, b1) and near(a1, b0))
