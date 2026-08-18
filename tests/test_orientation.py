"""Unit tests for OSD-based orientation correction.

Tesseract OSD is mocked. These tests never call Ollama.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from PIL import Image

import scan_recipe


def _make_image(size=(120, 80)) -> Image.Image:
    return Image.new("RGB", size, color=(255, 255, 255))


def _osd(rotate: int, confidence: float) -> dict:
    return {
        "page_num": 0,
        "orientation": (360 - rotate) % 360,
        "rotate": rotate,
        "orientation_conf": confidence,
        "script": "Latin",
        "script_conf": 5.0,
    }


def test_no_rotation_when_osd_reports_zero():
    image = _make_image()
    with patch.object(scan_recipe, "detect_osd", return_value=_osd(0, 12.5)) as mock_osd:
        result, diagnostics = scan_recipe.resolve_orientation(image, auto_rotate=True)

    mock_osd.assert_called_once()
    assert diagnostics["detected_rotation"] == 0
    assert diagnostics["confidence"] == 12.5
    assert diagnostics["applied"] is False
    assert diagnostics["reason"] == "already_upright"
    assert result.size == image.size
    assert result is image


@pytest.mark.parametrize(
    ("rotate", "expected_size"),
    [
        (90, (80, 120)),
        (180, (120, 80)),
        (270, (80, 120)),
    ],
)
def test_applies_clockwise_osd_rotation(rotate, expected_size):
    image = _make_image((120, 80))
    with patch.object(scan_recipe, "detect_osd", return_value=_osd(rotate, 15.0)):
        result, diagnostics = scan_recipe.resolve_orientation(image, auto_rotate=True)

    assert diagnostics["detected_rotation"] == rotate
    assert diagnostics["confidence"] == 15.0
    assert diagnostics["applied"] is True
    assert diagnostics["reason"] == "rotated"
    assert result.size == expected_size


def test_osd_failure_falls_back_without_rotating():
    image = _make_image()
    with patch.object(
        scan_recipe, "detect_osd", side_effect=RuntimeError("osd unavailable")
    ):
        result, diagnostics = scan_recipe.resolve_orientation(image, auto_rotate=True)

    assert diagnostics["detected_rotation"] == 0
    assert diagnostics["confidence"] is None
    assert diagnostics["applied"] is False
    assert diagnostics["reason"].startswith("osd_failed:")
    assert result.size == image.size
    assert result is image


def test_weak_confidence_skips_rotation():
    image = _make_image()
    with patch.object(scan_recipe, "detect_osd", return_value=_osd(90, 0.4)):
        result, diagnostics = scan_recipe.resolve_orientation(image, auto_rotate=True)

    assert diagnostics["detected_rotation"] == 90
    assert diagnostics["confidence"] == 0.4
    assert diagnostics["applied"] is False
    assert diagnostics["reason"] == "weak_confidence"
    assert result is image


def test_no_auto_rotate_skips_osd():
    image = _make_image()
    with patch.object(scan_recipe, "detect_osd") as mock_osd:
        result, diagnostics = scan_recipe.resolve_orientation(image, auto_rotate=False)

    mock_osd.assert_not_called()
    assert diagnostics["applied"] is False
    assert diagnostics["reason"] == "disabled"
    assert result is image


def test_orientation_runs_before_crop(tmp_path):
    """90° correction should swap dimensions before the fixed crop."""
    source = tmp_path / "page.jpg"
    _make_image((200, 100)).save(source)

    with patch.object(scan_recipe, "detect_osd", return_value=_osd(90, 20.0)):
        processed, diagnostics = scan_recipe.preprocess_image(
            str(source), mode="gray", auto_rotate=True
        )

    assert diagnostics["applied"] is True
    # After 90° CW: 100x200, then crop 3%/3%/3%/5% -> 94 x 184
    assert processed.size == (94, 184)


def test_save_preprocessed_writes_ocr_input(tmp_path):
    source = tmp_path / "page.jpg"
    out = tmp_path / "preprocessed.png"
    _make_image((160, 120)).save(source)

    with patch.object(scan_recipe, "detect_osd", return_value=_osd(0, 10.0)), patch(
        "scan_recipe.pytesseract.image_to_string", return_value="Serves 4\n"
    ):
        text, diagnostics = scan_recipe.run_ocr(
            str(source),
            auto_rotate=True,
            save_preprocessed=str(out),
        )

    assert text == "Serves 4"
    assert out.exists()
    assert diagnostics["applied"] is False
    saved = Image.open(out)
    assert saved.size[0] > 0 and saved.size[1] > 0


def test_format_orientation_diagnostic():
    line = scan_recipe.format_orientation_diagnostic(
        {
            "detected_rotation": 270,
            "confidence": 16.55,
            "applied": True,
            "reason": "rotated",
        }
    )
    assert line == "OCR orientation: detected=270° confidence=16.55 applied=yes"
