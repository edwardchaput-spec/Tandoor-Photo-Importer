import cv2
import numpy as np
from PIL import Image

import scan_recipe


def test_rectifies_detected_page_quadrilateral():
    canvas = np.full((1000, 800, 3), 45, dtype=np.uint8)
    page = np.array([[90, 70], [710, 125], [755, 930], [45, 885]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, page, (245, 245, 245))
    cv2.polylines(canvas, [page], True, (5, 5, 5), 8)

    corrected, diagnostics = scan_recipe.rectify_page(Image.fromarray(canvas))

    assert diagnostics["perspective_applied"] is True
    assert diagnostics["page_area_ratio"] > 0.5
    assert corrected.width > 500
    assert corrected.height > 700


def test_flattens_gentle_curved_text_baselines():
    canvas = np.full((900, 1200, 3), 250, dtype=np.uint8)
    xs = np.arange(100, 1100, dtype=np.int32)
    for baseline in range(120, 800, 65):
        curve = baseline + (22 * ((xs - 600) / 500) ** 2).astype(np.int32)
        points = np.column_stack((xs, curve)).astype(np.int32)
        cv2.polylines(canvas, [points], False, (20, 20, 20), 4)

    _, diagnostics = scan_recipe.flatten_page_curve(Image.fromarray(canvas))

    assert diagnostics["curve_lines"] >= 3
    assert diagnostics["dewarp_applied"] is True
    assert diagnostics["curve_pixels"] >= 5
