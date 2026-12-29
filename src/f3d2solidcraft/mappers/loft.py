"""Loft: a body through two or more sketch sections, one of which may be an apex point."""

from __future__ import annotations

import math
from itertools import pairwise
from types import SimpleNamespace

from f3d2solidcraft.geometry import _cross, entity_points, polygon_centroid
from f3d2solidcraft.mappers import JOIN_TOUCHING, Context, Unsupported, definition, register
from f3d2solidcraft.mappers.extrude import _by_entities, engine_profiles
from f3d2solidcraft.mappers.outputs import name_outputs, no_target
from f3d2solidcraft.mappers.picks import region_indexes
from f3d2solidcraft.model import Feature, Frame, LoftSection, Sketch, SketchEntity

_OPERATIONS = {"new_body": "new", "join": "join", "cut": "cut", "intersect": "intersect"}

# How close to the sketch's own (0, 0) a point entity is the origin marker rather than a point of
# the design. Measured over the corpus: **all 101 sketches** carry at least one point entity at
# exactly 0.0 / 0.0 — 63 carry exactly one and the other 38 carry two to ten of them — so the
# marker is something cadmpeg emits per sketch and not a point anybody drew. Any tolerance would do;
# this one is tight on purpose, so an apex a designer really put at the sketch origin is refused for
# having no point rather than built at the wrong place (spec section 113).
ORIGIN_DUST = 1e-9
# How close two point entities are the same apex. The corpus's one apex sketch lists its point
# **twice**, the two differing at the 14th decimal, and the design's own linear tolerance is
# 1e-5 mm — this is that order, like `revolve.AXIS_ORIGIN_DUST`.
APEX_DUST = 1e-6
# How far from parallel two unit normals may be (the sine between them) and their planes be parallel.
PARALLEL = 1e-9
# How much of an arc may run between two connectors. The closer, the nearer Fusion's walls, but some
# steps give walls the kernel then fails to join to the body beside them: on the one loft read 22.5, 30,
# 36 and 45 degrees do, and 20 does not.
ARC_STEP = math.radians(20.0)
# The most connectors `solid.loft` takes.
MAX_CONNECTORS = 64


def _apex(sketch: Sketch) -> tuple[float, float]:
    """The one point an apex section names, or a refusal saying how many it found.

    An apex is a sketch the file gives no loop and only points. Which point is the apex is not
    stated, so it is read: the origin marker is discounted and the rest are deduped. Exactly one
    distinct position is an answer; anything else is refused rather than picked from.
    """
    points = [e for e in sketch.entities if e.kind == "point"]
    away = [
        (float(e.geometry["position"]["u"]), float(e.geometry["position"]["v"]))
        for e in points
        if abs(float(e.geometry["position"]["u"])) > ORIGIN_DUST
        or abs(float(e.geometry["position"]["v"])) > ORIGIN_DUST
    ]
    distinct: list[tuple[float, float]] = []
    for p in away:
        if not any(abs(p[0] - q[0]) < APEX_DUST and abs(p[1] - q[1]) < APEX_DUST for q in distinct):
            distinct.append(p)
    if len(distinct) != 1:
        raise Unsupported(
            f"a section of this loft is a sketch with no loop, and its {len(points)} point(s) leave "
            f"{len(distinct)} distinct position(s) once the origin marker is discounted, so which "
            "one the apex is is not in the file"
        )
    return distinct[0]


def _outline(sketch: Sketch, section: LoftSection) -> list[SketchEntity]:
    """The entities round a section, in the file's order: the ring no other region it takes fills."""
    rings = [[use.entity for use in p.outer] for p in section.region_picks]
    filled = [{use.entity for use in hole} for p in section.region_picks for hole in p.holes]
    outer = [r for r in rings if set(r) not in filled]
    if len(outer) != 1:
        return []
    by_id = {e.id: e for e in sketch.entities}
    return [by_id[e] for e in outer[0] if e in by_id] if all(e in by_id for e in outer[0]) else []


def _length(points: list) -> float:
    return sum(math.dist(a, b) for a, b in pairwise(points))


def _corner_connectors(ctx: Context, sections: tuple[LoftSection, ...]) -> list[list[dict]]:
    """Where a full circle meets the corners of the outline it is lofted to, as Fusion pairs them.

    A circle has no corner, so each kernel chooses: SolidCraft pairs a corner with the point of the
    circle in the same direction from the middle. Read off the ruled face of a private design's loft
    (a circle to a slot), Fusion does so for the corner the outline starts at, the start of the first
    curve the file lists, and spaces the outline along the circle by its length, corners and all.
    Between two connectors the engine runs an arc by its own parameter, so an arc is held along the way
    too (`ARC_STEP`): on that loft it took the volume from 3e-4 to 1e-5 of Fusion's own measure. Empty
    unless the loft is one full circle and one outline of lines and arcs, on parallel planes.
    """
    if len(sections) != 2:
        return []
    sketches = [ctx.design.sketches[s.value] for s in sections]
    outlines = [_outline(k, s) for k, s in zip(sketches, sections)]
    circles = [len(o) == 1 and o[0].kind == "circle" for o in outlines]
    if circles.count(True) != 1:
        return []
    round_, other = (0, 1) if circles[0] else (1, 0)
    curves = outlines[other]
    if len(curves) < 2 or any(e.kind not in ("line", "arc") for e in curves):
        return []
    here, there = sketches[round_].frame, sketches[other].frame
    if here is None or there is None or math.dist(_cross(here.normal, there.normal), (0, 0, 0)) > PARALLEL:
        return []
    # The corners in turn: each curve's points run the way that ends where the next one starts.
    paths = [entity_points(e) for e in curves]
    first = min(math.dist(paths[0][-1], p) for p in (paths[1][0], paths[1][-1]))
    back = min(math.dist(paths[0][0], p) for p in (paths[1][0], paths[1][-1]))
    forward = [first <= back]
    end = paths[0][-1] if forward[0] else paths[0][0]
    for path in paths[1:]:
        forward.append(math.dist(end, path[0]) <= math.dist(end, path[-1]))
        end = path[-1] if forward[-1] else path[0]
    outline = [p for path, ahead in zip(paths, forward) for p in (path if ahead else path[::-1])]
    seen = [_across(there, here, p) for p in outline]
    middle = polygon_centroid(seen)
    turn = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(seen, seen[1:] + seen[:1]))
    start = math.atan2(seen[0][1] - middle[1], seen[0][0] - middle[0]) / (2 * math.pi)
    lengths = [_length(path) for path in paths]
    circle = ctx.curve_ids.get(outlines[round_][0].id, ())
    drawn = [ctx.curve_ids.get(e.id, ()) for e in curves]
    if len(circle) != 1 or any(len(d) != 1 for d in drawn):
        return []
    connectors, run = [], 0.0
    for entity, (curve,), ahead, length in zip(curves, drawn, forward, lengths):
        pieces = _held(entity)
        for piece in range(pieces):
            along = (run + length * piece / pieces) / sum(lengths)
            on_circle = {"curve": circle[0], "at": (start + math.copysign(along, turn)) % 1.0}
            pair = [on_circle, {"curve": curve, "at": (piece if ahead else pieces - piece) / pieces}]
            connectors.append(pair if round_ == 0 else pair[::-1])
        run += length
    return connectors if len(connectors) <= MAX_CONNECTORS else []


def _held(entity: SketchEntity) -> int:
    """How many connectors hold a curve of an outline: its start, and one each `ARC_STEP` of an arc."""
    if entity.kind != "arc":
        return 1
    swept = abs(float(entity.geometry["end_angle"]) - float(entity.geometry["start_angle"]))
    return max(1, math.ceil(swept / ARC_STEP - PARALLEL))


def _across(there: Frame, here: Frame, point) -> tuple[float, float]:
    """A point of one sketch in the coordinates of a parallel one."""
    v = _cross(there.normal, there.u_axis)
    at = [
        o + point[0] * a + point[1] * b - h for o, a, b, h in zip(there.origin, there.u_axis, v, here.origin)
    ]
    axes = (here.u_axis, _cross(here.normal, here.u_axis))
    return tuple(sum(x * c for x, c in zip(at, axis)) for axis in axes)


def _section_regions(ctx: Context, section: LoftSection, name: str) -> list[int] | None:
    """The engine regions a section takes of its sketch, or None for a sketch that holds only one.

    Sent as the whole sketch, a section of two nested outlines is an outline with a hole in it: read on
    a private design, whose section takes the ring and the region inside it, so one outline and no
    hole. Which regions a section takes is therefore the file's to say, or Fusion's, never assumed.
    """
    profiles = engine_profiles(ctx, name)
    if section.fusion_picks:
        return region_indexes(ctx, list(section.fusion_picks), name)
    if section.region_picks:
        held = SimpleNamespace(sketch=section.value, region_picks=section.region_picks)
        found = _by_entities(ctx, held, profiles)
        if found is not None:
            return found
    if len(profiles) == 1:
        return None
    raise Unsupported(
        f"a section of this loft takes part of '{name}', which holds {len(profiles)} regions, and which "
        "of them is not known"
    )


@register("Loft")
@definition("loft")
def map_loft(feature: Feature, ctx: Context) -> list[str] | tuple[str, list[str]]:
    """Rebuild a loft from the sections the file names, and report what the engine answers.

    The corpus's one loft resolves **whole** — two sketch sections, no guides, `new_body`, open,
    solid — which makes this family unlike every wall of section 108: there is nothing opaque to
    work around. What stops it is the engine, and the engine says so itself. Measured on it
    (spec section 113):

    | sections | `solid.loft` |
    | --- | --- |
    | a rectangle to a point | builds a pyramid |
    | a circle to a circle | builds a frustum |
    | **a circle to a point** | *"not supported yet: lofting curved sections to a point"* |

    The corpus's loft is a degree 5 nurbs to a point, so it lands on the one combination the engine
    refuses, in either section order. **No limit of its own is written here for that**: the recipe
    is handed over and `CommandRefused` carries the engine's own sentence into the report, where it
    reads "refused by SolidCraft" rather than "no mapper for Solevación" — which is what the report
    said before this mapper, and which was false (section 109 made the same point for `Combine`).

    The leverage, for whoever reads this when the engine gains the case: the loft heads **6
    cascades** in `soporte controles` — a shell, four chamfers and a sphere primitive — so its
    ceiling is 7 features. A ceiling, not a promise: section 112 measured why.
    """
    loft = feature.loft
    if loft is None:
        raise Unsupported(
            f"cadmpeg decoded this loft as {feature.definition_kind!r}, so the file hands over no "
            "sections to rebuild it from"
        )
    if not loft.solid:
        raise Unsupported("this loft makes a surface, not a solid")
    if loft.guides:
        # `solid.loft` takes sections and nothing else, so a loft the file shapes with guide curves
        # would come out a different body. None of the corpus's does: its one loft names
        # `guidance {kind: "guides", path: []}`.
        raise Unsupported(
            f"this loft is shaped by {loft.guides} guide curve(s) ({loft.guidance_kind}), which "
            "`solid.loft` does not take, so building it from the sections alone would be a "
            "different body"
        )
    if loft.closed:
        raise Unsupported("this loft closes back on its first section, which `solid.loft` does not take")
    if loft.ruled or loft.linearize:
        switches = ", ".join(n for n, on in (("ruled", loft.ruled), ("linearize", loft.linearize)) if on)
        raise Unsupported(f"this loft is {switches}, which `solid.loft` has no switch for")
    if len(loft.sections) < 2:
        raise Unsupported(f"this loft names {len(loft.sections)} section(s) and a loft needs two")
    if any(s.kind != "sketch" for s in loft.sections):
        kinds = ", ".join(sorted({s.kind for s in loft.sections if s.kind != "sketch"}))
        raise Unsupported(f"a section of this loft is a {kinds}, not a sketch of the design")
    if loft.op not in _OPERATIONS:
        raise Unsupported(f"loft operation {loft.op}")

    sections, apexes = [], []
    for section in loft.sections:
        sketch = ctx.design.sketches.get(section.value)
        name = ctx.sketch_names.get(section.value)
        if sketch is None or name is None:
            raise Unsupported("a section of this loft names a sketch that was not rebuilt")
        if section.value in ctx.partial_sketches:
            # Same reason as an extrude's (spec section 87): the sketch is in the design but short
            # an entity this converter cannot draw, so a body through it is a body through a
            # section Fusion did not have.
            raise Unsupported("a section of this loft is missing an entity this converter cannot draw")
        if section.region_picks or section.fusion_picks or sketch.profiles:
            profiles = _section_regions(ctx, section, name)
            sections.append({"sketch": name, **({} if profiles is None else {"profiles": profiles})})
            continue
        # No loop: an apex. The point has to be in the engine's sketch to be named, and `map_sketch`
        # draws no point entity at all — so it is drawn here, for the one sketch a loft asks it of,
        # with an id of this feature's own. A loft that then fails is rolled back by the replay with
        # the point in it, so a refusal leaves the sketch as it was.
        point_id = f"loft{feature.ordinal}apex"
        apexes.append((name, point_id, _apex(sketch)))
        sections.append({"sketch": name, "point": point_id})

    operation = _OPERATIONS[loft.op]
    targets = [ctx.body_names[o] for o in feature.outputs if o in ctx.body_names]
    if operation != "new" and not targets:
        raise no_target(ctx, operation)
    warnings: list[str] = []
    for name, point_id, (u, v) in apexes:
        ctx.engine.execute("sketch.edit", {"sketch": name})
        ctx.engine.execute("sketch.point", {"point": [u, v], "id": point_id})
        ctx.engine.execute("sketch.finish", {})
        warnings.append(f"the apex of this loft was drawn into '{name}' at ({u:.3f}, {v:.3f})")
    params = {
        "sections": sections,
        "operation": operation,
        "name": feature.name,
        "touching": JOIN_TOUCHING,
    }
    if operation != "new":
        params["targets"] = targets
    connectors = _corner_connectors(ctx, loft.sections)
    if connectors:
        params["connectors"] = connectors
        warnings.append(
            "the corners of one section meet the circle of the other where Fusion's lofts have them, "
            "spaced along it as they are along the outline"
        )
    out = ctx.engine.execute("solid.loft", params)
    name_outputs(feature, ctx, out, warnings)
    # Where the corners meet the circle is how Fusion lofts, not a reading of this file.
    return ("inferred", warnings) if connectors else warnings
