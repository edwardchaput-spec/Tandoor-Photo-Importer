import json
import uuid
from unittest.mock import patch

from werkzeug.datastructures import MultiDict

import web_app
from tandoor_client import TandoorUncertainError


def sample_recipe():
    return {
        "title": "Soup", "description": "", "servings": "4",
        "prep_time": "10 minutes", "cook_time": "20 minutes",
        "ingredients": [{"raw": "1 onion", "amount": "1", "unit": "", "food": "onion", "note": ""}],
        "steps": [{"order": 1, "text": "Cook the onion."}], "notes": "",
        "source": "ocr-scan", "book_title": "", "book_author": "", "page_number": "",
    }


def make_draft(tmp_path):
    draft_id = str(uuid.uuid4())
    path = tmp_path / draft_id
    path.mkdir()
    (path / "photo.jpg").write_bytes(b"not read in this test")
    (path / "draft.json").write_text(json.dumps({
        "id": draft_id, "image": "photo.jpg", "ocr_text": "recipe text",
        "diagnostics": {"detected_rotation": 0, "confidence": 10, "applied": False, "selected_psm": "3"},
        "recipe": sample_recipe(), "submitted": False, "submission_state": "draft",
    }))
    return draft_id


def form_data(csrf, confirmed=False):
    data = MultiDict([
        ("csrf_token", csrf), ("title", "Soup"), ("description", ""),
        ("servings", "4"), ("prep_time", "10 minutes"), ("cook_time", "20 minutes"),
        ("ingredient_raw", "1 onion"), ("ingredient_amount", "1"),
        ("ingredient_unit", ""), ("ingredient_food", "onion"), ("ingredient_note", ""),
        ("step_text", "Cook the onion."), ("notes", ""), ("book_title", ""),
        ("book_author", ""), ("page_number", ""),
    ])
    if confirmed:
        data.add("review_confirmed", "yes")
    return data


def test_submit_requires_explicit_review_and_blocks_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "DATA_DIR", tmp_path)
    web_app.app.config.update(TESTING=True, SECRET_KEY="test-secret")
    draft_id = make_draft(tmp_path)
    client = web_app.app.test_client()
    client.get(f"/draft/{draft_id}")
    with client.session_transaction() as sess:
        csrf = sess["csrf_token"]

    with patch.object(web_app.TandoorClient, "create_recipe", return_value={"id": 88}) as create:
        response = client.post(f"/draft/{draft_id}/submit", data=form_data(csrf))
        assert response.status_code == 302
        create.assert_not_called()

        response = client.post(f"/draft/{draft_id}/submit", data=form_data(csrf, True))
        assert response.status_code == 200
        create.assert_called_once()

        response = client.post(f"/draft/{draft_id}/submit", data=form_data(csrf, True))
        assert response.status_code == 302
        create.assert_called_once()

    saved = json.loads((tmp_path / draft_id / "draft.json").read_text())
    assert saved["submitted"] is True
    assert saved["submission_state"] == "submitted"
    assert saved["tandoor_recipe_id"] == 88


def test_uncertain_submission_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "DATA_DIR", tmp_path)
    web_app.app.config.update(TESTING=True, SECRET_KEY="test-secret")
    draft_id = make_draft(tmp_path)
    client = web_app.app.test_client()
    client.get(f"/draft/{draft_id}")
    with client.session_transaction() as sess:
        csrf = sess["csrf_token"]

    with patch.object(
        web_app.TandoorClient, "create_recipe",
        side_effect=TandoorUncertainError("Verify before retrying"),
    ) as create:
        first = client.post(
            f"/draft/{draft_id}/submit", data=form_data(csrf, True)
        )
        second = client.post(
            f"/draft/{draft_id}/submit", data=form_data(csrf, True)
        )

    assert first.status_code == 302
    assert second.status_code == 302
    create.assert_called_once()
    saved = json.loads((tmp_path / draft_id / "draft.json").read_text())
    assert saved["submission_state"] == "uncertain"

    resolved = client.post(
        f"/draft/{draft_id}/resolve",
        data={"csrf_token": csrf, "verified_absent": "yes"},
    )
    assert resolved.status_code == 302
    saved = json.loads((tmp_path / draft_id / "draft.json").read_text())
    assert saved["submission_state"] == "draft"


def test_unexpected_submission_error_is_persisted_as_uncertain(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "DATA_DIR", tmp_path)
    web_app.app.config.update(TESTING=True, SECRET_KEY="test-secret")
    draft_id = make_draft(tmp_path)
    client = web_app.app.test_client()
    client.get(f"/draft/{draft_id}")
    with client.session_transaction() as sess:
        csrf = sess["csrf_token"]

    with patch.object(
        web_app.TandoorClient, "create_recipe", side_effect=RuntimeError("boom")
    ):
        response = client.post(
            f"/draft/{draft_id}/submit", data=form_data(csrf, True)
        )

    assert response.status_code == 302
    saved = json.loads((tmp_path / draft_id / "draft.json").read_text())
    assert saved["submission_state"] == "uncertain"


def test_draft_deletion_removes_private_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "DATA_DIR", tmp_path)
    web_app.app.config.update(TESTING=True, SECRET_KEY="test-secret")
    draft_id = make_draft(tmp_path)
    client = web_app.app.test_client()
    client.get(f"/draft/{draft_id}")
    with client.session_transaction() as sess:
        csrf = sess["csrf_token"]

    response = client.post(
        f"/draft/{draft_id}/delete", data={"csrf_token": csrf}
    )

    assert response.status_code == 302
    assert not (tmp_path / draft_id).exists()
