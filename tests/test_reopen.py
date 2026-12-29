"""A saved design that opens as it was saved: references kept once a body beside them goes, and the check."""

import math

import pytest

from f3d2solidcraft.engine import CommandRefused, Engine, repick_lost
from f3d2solidcraft.verify import Verification, check_reopened

LENGTH, WIDTH, HEIGHT, CORNER = 40.0, 30.0, 10.0, 3.0


def _rimmed_block(engine: Engine, name: str) -> None:
    """A block with rounded corners and a 1 x 2 mm rim swept along its top edges, joined to it alone."""
    a, b, r = LENGTH, WIDTH, CORNER
    lines = [((r, 0), (a - r, 0)), ((a, r), (a, b - r)), ((a - r, b), (r, b)), ((0, b - r), (0, r))]
    centers = [(a - r, r), (a - r, b - r), (r, b - r), (r, r)]
    engine.execute("sketch.create", {"plane": "XY", "name": f"{name} outline"})
    for i, (start, end) in enumerate(lines):
        engine.execute("sketch.line", {"points": [start, end]})
        arc = {"center": centers[i], "start": end, "end": lines[(i + 1) % 4][0]}
        engine.execute("sketch.arc.center_point", arc)
    engine.execute("sketch.finish", {})
    body = {"operation": "new", "name": f"{name} body", "body_name": name}
    engine.execute(
        "solid.extrude", {"sketch": f"{name} outline", "profiles": [0], "distance": HEIGHT, **body}
    )
    plane = {"origin": [a / 2, 0, HEIGHT], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    engine.execute("sketch.create", {"plane": plane, "name": f"{name} profile"})
    engine.execute("sketch.line", {"points": [[0, -1], [1, -1], [1, 1], [0, 1]], "closed": True})
    engine.execute("sketch.finish", {})
    k = r * math.sqrt(0.5)
    path = [(a / 2, 0), (a - r + k, r - k), (a, b / 2), (a - r + k, b - r + k)]
    path += [(a / 2, b), (r - k, b - r + k), (0, b / 2), (r - k, r - k)]
    engine.execute(
        "solid.sweep",
        {
            "sketch": f"{name} profile",
            "profiles": [0],
            "path_body": name,
            "path_edges": [[x, y, HEIGHT] for x, y in path],
            "operation": "join",
            "targets": [name],
            "name": f"{name} rim",
        },
    )


def test_a_chamfer_named_after_a_body_that_goes_is_made_again(tools, tmp_path):
    """On the engine: a twin at the same place lends its face names to the part, then is deleted."""
    with Engine(tools.solidcraft_cli, [tmp_path]) as engine:
        engine.new_design("twins")
        _rimmed_block(engine, "Twin")
        twin = engine.timeline_ids()
        _rimmed_block(engine, "Part")
        sides = [(LENGTH / 2, 0), (LENGTH, WIDTH / 2), (LENGTH / 2, WIDTH), (0, WIDTH / 2)]
        edges = [[x, y, HEIGHT + 1] for x, y in sides]
        engine.execute("solid.chamfer", {"body": "Part", "edges": edges, "distance": 0.3, "name": "Edge"})
        (whole,) = engine.body_readings(["Part"])
        engine.execute("timeline.delete", {"features": twin})
        repick_lost(engine)
        assert engine.timeline_errors() == {}
        (healed,) = engine.body_readings(["Part"])
        assert healed["volume_mm3"] == pytest.approx(whole["volume_mm3"], rel=1e-9)
        saved = tmp_path / "part.sc"
        engine.save(saved)
        assert check_reopened(engine, saved, [whole]) == []


class _Timeline:
    """A timeline whose failed features are cured by making them again, unless refused."""

    def __init__(self, errors: dict, made: dict, refused: tuple[int, ...] = ()):
        self.errors, self.made, self.refused, self.calls = errors, made, refused, []

    def timeline_errors(self):
        return {k: v for k, v in self.errors.items() if v}

    def execute(self, command, params):
        self.calls.append((command, params["feature"], params["command"]))
        if params["feature"] in self.refused:
            raise CommandRefused(command, "no such edge")
        self.errors[params["feature"]] = None


def test_only_what_this_run_made_is_made_again_and_a_refusal_leaves_it_failed():
    engine = _Timeline(
        {1: ("A", "lost"), 2: ("B", "lost"), 3: ("C", "lost")},
        {1: ("solid.chamfer", {}), 2: ("solid.fillet", {})},
        refused=(2,),
    )
    assert repick_lost(engine) == ["A"]
    assert engine.calls == [
        ("timeline.redefine", 1, "solid.chamfer"),
        ("timeline.redefine", 2, "solid.fillet"),
    ]


def _reading(name: str, volume: float = 1000.0) -> dict:
    box = {"min": [0.0] * 3, "max": [10.0] * 3}
    return {"name": name, "faces": 6, "volume_mm3": volume, "bbox": box, "center_of_mass": [5.0] * 3}


class _Reopened:
    def __init__(self, bodies, errors=None, refuses=False):
        self.bodies, self.errors, self.refuses = bodies, errors or {}, refuses

    def open(self, path):
        if self.refuses:
            raise CommandRefused("doc.open", "not a design")

    def timeline_errors(self):
        return self.errors

    def body_readings(self):
        return list(self.bodies)


def test_what_the_reopened_file_shows_otherwise_is_said(tmp_path):
    saved = [_reading("Body1"), _reading("Body2")]
    assert check_reopened(_Reopened(saved), tmp_path, saved) == []
    failing = _Reopened([_reading("Body1"), _reading("Body2", 1010.0)], {7: ("Edge", "lost its edge")})
    assert check_reopened(failing, tmp_path, saved) == [
        "Edge fails: lost its edge",
        "the body 'Body2' is not the one that was saved",
    ]
    assert check_reopened(_Reopened([], refuses=True), tmp_path, saved) == [
        "the saved file does not open: not a design"
    ]


def test_a_design_that_reopens_otherwise_is_not_verified():
    assert Verification().ok
    assert not Verification(reopen_errors=["Edge fails: lost its edge"]).ok
