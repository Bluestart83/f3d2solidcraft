"""The host side of the reference recorded in Fusion; what runs in Fusion needs Fusion."""

import importlib.util
import runpy
import zipfile
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "fusion_parameters.py"
_spec = importlib.util.spec_from_file_location("fusion_parameters", _PATH)
fusion_parameters = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fusion_parameters)


@pytest.mark.parametrize(
    ("value", "unit", "is_count", "wanted"),
    [
        (20.0, "mm", False, 21.0),
        (-3.0, "mm", False, -3.15),
        (0.0, "mm", False, 0.5),
        (0.0, "deg", False, 1.0),
        (360.0, "deg", False, 342.0),
        (6.0, "", True, 7.0),
    ],
)
def test_the_step_suits_what_the_parameter_measures(value, unit, is_count, wanted):
    assert fusion_parameters.step_of(value, unit, is_count) == pytest.approx(wanted)


def test_a_step_that_fails_is_tried_the_other_way():
    assert fusion_parameters.steps_of(20.0, "mm", False) == pytest.approx([21.0, 19.0])
    assert fusion_parameters.steps_of(4.0, "", True) == [5.0, 3.0]
    assert fusion_parameters.steps_of(2.0, "", True) == [3.0]
    assert fusion_parameters.steps_of(0.0, "mm", False) == [0.5]


def test_the_source_sent_to_fusion_carries_the_request_and_does_not_run_the_host_side(tmp_path):
    sent = tmp_path / "sent.py"
    sent.write_text(fusion_parameters.source_for({"path": "/x.f3d"}), encoding="utf-8")
    scope = runpy.run_path(str(sent), run_name="__main__")
    assert scope["REQUEST"] == {"path": "/x.f3d"}


def test_a_package_gives_its_one_design(tmp_path):
    package = tmp_path / "drawing.f3z"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("a.f2d", b"drawing")
        archive.writestr("b.f3d", b"design")
    assert fusion_parameters.design_member(package, tmp_path).read_bytes() == b"design"
