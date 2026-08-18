from unittest.mock import patch

from PIL import Image

import web_app


def test_non_image_signature_is_rejected_before_pillow(tmp_path):
    source = tmp_path / "upload"
    destination = tmp_path / "photo.jpg"
    source.write_bytes(b"%!PS-Adobe-3.0 EPSF-3.0\n%%BeginBinary: -1\n")

    with patch.object(web_app.Image, "open") as image_open:
        try:
            web_app.canonicalize_upload(source, destination)
        except ValueError as exc:
            assert "JPEG, PNG, or WebP" in str(exc)
        else:
            raise AssertionError("crafted input was accepted")
    image_open.assert_not_called()


def test_canonical_upload_strips_exif_and_applies_orientation(tmp_path):
    source = tmp_path / "upload"
    destination = tmp_path / "photo.jpg"
    image = Image.new("RGB", (300, 200), "white")
    exif = Image.Exif()
    exif[270] = "private description"
    exif[274] = 6
    image.save(source, "JPEG", exif=exif)

    web_app.canonicalize_upload(source, destination)

    with Image.open(destination) as canonical:
        assert canonical.size == (200, 300)
        assert not canonical.getexif()


def test_production_ui_fails_closed_without_secrets(monkeypatch):
    previous_testing = web_app.app.config["TESTING"]
    web_app.app.config["TESTING"] = False
    monkeypatch.delenv("IMPORTER_PASSWORD", raising=False)
    monkeypatch.delenv("IMPORTER_SECRET_KEY", raising=False)
    try:
        client = web_app.app.test_client()
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 503
    finally:
        web_app.app.config["TESTING"] = previous_testing


def test_html_is_rejected_from_review():
    recipe = {
        "title": "Soup", "description": "", "servings": "4",
        "prep_time": "", "cook_time": "",
        "ingredients": [
            {"raw": "1 onion", "amount": "1", "unit": "", "food": "onion", "note": ""}
        ],
        "steps": [{"order": 1, "text": '<img src=x onerror=alert(1)>Cook.'}],
        "notes": "", "source": "ocr-scan", "book_title": "",
        "book_author": "", "page_number": "",
    }
    assert "Remove HTML markup before importing" in web_app.review_errors(recipe)
