"""A sketch's pattern, whose count and extent stay parameters of the converted design."""

import math

import pytest

from f3d2solidcraft.engine import Engine
from f3d2solidcraft.mappers import Context
from f3d2solidcraft.mappers.params import add_parameters
from f3d2solidcraft.mappers.sketch import build_sketch
from f3d2solidcraft.model import Design, Frame, Parameter, Sketch, SketchConstraint, SketchEntity
from f3d2solidcraft.parametric import driving_names

FRAME = Frame(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), u_axis=(1.0, 0.0, 0.0))


def _circle(name, u, v, radius=1.0):
    return SketchEntity(name, "circle", False, {"center": {"u": u, "v": v}, "radius": radius})


def _direction(count, amount, **more):
    row = {"spacing": "span", "count": count, "count_parameter": "d1", "amount": amount}
    return {**row, "amount_parameter": "d2", "angle": None, "line": None, **more}


def _count(tools, entities, pattern, parameters, change):
    """How many curves the sketch has once the parameters are changed, and the warnings."""
    kind = pattern.pop("kind")
    sketch = Sketch(
        id="s",
        frame=FRAME,
        entities=tuple(entities),
        profiles=(),
        constraints=(SketchConstraint(kind, {"kind": kind, "pattern": pattern}),),
    )
    design = Design(source="", parameters=parameters, sketches={"s": sketch}, features=[], bodies=[])
    with Engine(tools.solidcraft_cli) as eng:
        eng.new_design()
        ctx = Context(eng, design, {}, {}, {}, {}, {})
        add_parameters(ctx)
        warnings = build_sketch(sketch, "probe", ctx)
        assert ctx.curve_ids.keys() == {e.id for e in entities}
        for name, expression in change.items():
            listed = eng.query("parameters.list", {"filter": "all"})["parameters"]
            assert ctx.param_names[name] in driving_names(listed)
            eng.execute("parameters.change", {"name": ctx.param_names[name], "expression": expression})
        return eng.query("sketch.inspect", {"sketch": "probe"})["curves"], warnings


COUNT = Parameter("d1", "4", "C-Pattern1-Count", "", None)


def test_a_circular_pattern_takes_one_more_copy(tools):
    entities = [
        _circle(f"c{i}", 10 * math.cos(i * math.pi / 2), 10 * math.sin(i * math.pi / 2)) for i in range(4)
    ]
    pattern = {
        "kind": "circular_pattern",
        "seed": ["c0"],
        "instances": [{"index": [i], "entities": [f"c{i}"]} for i in (1, 2, 3)],
        "center": {"kind": "frame", "frame": "origin"},
        "directions": [_direction(4, 360.0)],
    }
    angle = Parameter("d2", "360.0 deg", "C-Pattern1-Angle", "deg", None)
    curves, warnings = _count(tools, entities, pattern, [COUNT, angle], {"d1": "5"})
    assert len(curves) == 5
    assert not [w for w in warnings if "pattern" in w]


def test_a_pattern_in_two_directions_follows_its_extent(tools):
    entities = [_circle(f"c{i}{j}", -10.0 * i, 6.0 * j) for i in range(4) for j in range(2)]
    pattern = {
        "kind": "linear_pattern",
        "seed": ["c00"],
        "instances": [
            {"index": [i, j], "entities": [f"c{i}{j}"]} for i in range(4) for j in range(2) if i or j
        ],
        "directions": [
            _direction(4, -30.0, angle=0.0),
            _direction(2, 6.0, angle=90.0, count_parameter=None, amount_parameter=None),
        ],
    }
    extent = Parameter("d2", "-30 mm", "R-Pattern1-uDistance", "mm", -30.0)
    curves, warnings = _count(tools, entities, pattern, [COUNT, extent], {"d2": "-36 mm"})
    assert min(c["center_at"][0] for c in curves) == pytest.approx(-36)
    assert len(curves) == 8
    assert not [w for w in warnings if "pattern" in w]


def test_copies_that_are_not_where_the_file_has_them_are_drawn_instead(tools):
    entities = [_circle("c0", 10.0, 0.0), _circle("c1", 0.0, 11.0)]
    pattern = {
        "kind": "circular_pattern",
        "seed": ["c0"],
        "instances": [{"index": [1], "entities": ["c1"]}],
        "center": {"kind": "frame", "frame": "origin"},
        "directions": [_direction(2, 90.0, count_parameter=None, amount_parameter=None)],
    }
    curves, warnings = _count(tools, entities, pattern, [], {})
    assert sorted(c["center_at"][1] for c in curves) == pytest.approx([0, 11])
    assert [w for w in warnings if "not where the file has them" in w]


def test_a_pattern_too_large_for_the_engine_to_list_is_made_all_the_same(tools):
    """Past some size the engine's reply counts the curves instead of naming them."""
    entities = [_circle(f"c{i}_{j}", 3.0 * i, 3.0 * j) for i in range(20) for j in range(10)]
    pattern = {
        "kind": "linear_pattern",
        "seed": ["c0_0"],
        "instances": [
            {"index": [i, j], "entities": [f"c{i}_{j}"]} for i in range(20) for j in range(10) if i or j
        ],
        "directions": [
            _direction(20, 57.0, angle=0.0, count_parameter=None, amount_parameter=None),
            _direction(10, 27.0, angle=90.0, count_parameter=None, amount_parameter=None),
        ],
    }
    curves, warnings = _count(tools, entities, pattern, [], {})
    assert len(curves) == 200
    assert not [w for w in warnings if "pattern" in w]
