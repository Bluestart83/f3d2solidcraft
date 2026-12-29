"""A fillet or chamfer whose edge groups all share one size is one edge operation on all their edges."""

import math

import pytest

from f3d2solidcraft.engine import Engine
from f3d2solidcraft.mappers import Context
from f3d2solidcraft.mappers.edges import map_fillet
from f3d2solidcraft.model import Design, EdgeOp, Feature
from f3d2solidcraft.reader.cadir import _edge_op


def _group(edges, radius=2.0) -> dict:
    return {
        "edges": {"kind": "historical", "value": {"state": "s", "edges": edges}},
        "radius": {"kind": "constant", "radius": radius},
    }


POINTS = {"s": {"e1": (0.0, 0.0, 0.0), "e2": (1.0, 0.0, 0.0), "e3": (2.0, 0.0, 0.0)}}


def test_groups_of_one_size_are_read_as_one():
    op = _edge_op({"definition": "fillet", "groups": [_group(["e1"]), _group(["e2", "e3"])]}, POINTS)
    assert (op.kind, op.value, op.edge_count) == ("fillet", 2.0, 3)
    assert op.edge_points == ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))


def test_groups_of_different_sizes_keep_each_edge_its_radius_and_parameter():
    groups = [{**_group(["e1"]), "parameter": "d1"}, _group(["e2", "e3"], 1.0)]
    op = _edge_op({"definition": "fillet", "groups": groups}, POINTS)
    assert op.edge_radii == ((2.0, "d1"), (1.0, None), (1.0, None))
    assert op.edge_points == tuple(POINTS["s"][e] for e in ("e1", "e2", "e3"))


def test_a_group_with_an_edge_the_file_gives_no_point_for_is_not_read():
    groups = [_group(["e1"]), _group(["e9"], 1.0)]
    assert _edge_op({"definition": "fillet", "groups": groups}, POINTS) is None


def _filleted(tools, tmp_path, boxes, points, radii):
    """The volume left and the fillets it took, for one feature of several radii."""
    op = EdgeOp("fillet", radii[0], None, len(points), points, edge_radii=tuple((r, None) for r in radii))
    feature = Feature(9, "Fillet1", "Fillet", "fillet", False, ("b",), edge_op=op)
    with Engine(tools.solidcraft_cli, [tmp_path]) as eng:
        eng.new_design()
        for corner, size in boxes:
            join = {"operation": "join", "targets": eng.body_names()} if eng.body_names() else {}
            eng.execute(
                "solid.box", {**dict(zip(("length", "width", "height"), size)), "corner": corner, **join}
            )
        ctx = Context(eng, Design("", [], {}, [feature], []), {}, {}, {}, {"b": eng.body_names()[0]}, {})
        said = map_fillet(feature, ctx)
        (body,) = eng.measure()["bodies"]
        return body["volume_mm3"], len(eng.timeline_ids()) - len(boxes), said


def test_edges_of_two_radii_are_one_fillet(tools, tmp_path):
    points = ((20.0, 0.0, 10.0), (20.0, 20.0, 10.0))
    volume, fillets, _ = _filleted(tools, tmp_path, [([0, 0, 0], (40, 20, 10))], points, (2.0, 1.0))
    assert volume == pytest.approx(8000 - (1 - math.pi / 4) * (4 + 1) * 40)
    assert fillets == 1


def test_edges_a_hair_apart_are_rounded_one_run_after_the_other(tools, tmp_path):
    """A tab set back 0.02 mm from its plate: refused in one fillet, built corners first."""
    boxes = [([0, -4, 0], (40, 8, 3)), ([40, -3.98, 0], (5, 7.96, 3))]
    points = ((20.0, 4.0, 3.0), (42.5, 3.98, 3.0), (45.0, 0.0, 3.0))
    volume, fillets, said = _filleted(tools, tmp_path, boxes, points, (1.0, 1.0, 0.5))
    assert fillets == 2 and "corner first" in " ".join(said)
    assert 1060 < volume < 1079.4
