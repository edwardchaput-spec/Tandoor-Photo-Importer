from unittest.mock import patch

from PIL import Image

import scan_recipe


def test_score_penalizes_symbol_noise():
    clean = "Serves 4\n2 tablespoons butter\nCook in the oven for 20 minutes."
    noisy = "@@@ ### === Q0O0O0 !!! xXx"
    assert scan_recipe.score_ocr_text(clean) > scan_recipe.score_ocr_text(noisy)


def test_best_ocr_selects_highest_scoring_layout():
    image = Image.new("L", (100, 100), 255)
    outputs = [
        ("Ingredients\n2 tablespoons butter\nCook in the oven for 20 minutes.", 91.0),
        ("@@@ ### gibberish ===", 20.0),
        ("short", 10.0),
    ]
    with patch.object(
        scan_recipe, "prepare_document",
        return_value=(
            {"gray": image, "adaptive": image},
            {"detected_rotation": 0, "confidence": 10, "applied": False},
        ),
    ), patch.object(scan_recipe, "ocr_candidate", side_effect=outputs):
        text, diagnostics = scan_recipe.run_best_ocr("unused.jpg")

    assert text.startswith("Ingredients")
    assert diagnostics["selected_psm"] == "3"
    assert set(diagnostics["candidate_scores"]) == {"3", "4", "6"}


def test_portrait_page_adds_left_column_ingredient_reference():
    image = Image.new("L", (100, 160), 255)
    outputs = [
        ("Ingredients and instructions " * 8, 90.0),
        ("Ingredients and instructions " * 7, 85.0),
        ("Ingredients and instructions " * 6, 80.0),
        ("1 litre milk\n60 g butter\n120 g cheese\n" * 4, 92.0),
    ]
    with patch.object(
        scan_recipe, "prepare_document",
        return_value=(
            {"gray": image, "adaptive": image},
            {"detected_rotation": 0, "confidence": 10, "applied": False},
        ),
    ), patch.object(scan_recipe, "ocr_candidate", side_effect=outputs):
        text, diagnostics = scan_recipe.run_best_ocr("unused.jpg")

    assert "LEFT COLUMN OCR REFERENCE:" in text
    assert "1 litre milk" in text
    assert diagnostics["column_reference"] is True


def test_normalization_does_not_guess_at_reviewed_times():
    recipe = {
        "title": "Slow roast", "description": "", "servings": "4",
        "prep_time": "40 minutes", "cook_time": "410 minutes",
        "ingredients": [], "steps": [], "notes": "", "source": "ocr-scan",
        "book_title": "", "book_author": "", "page_number": "",
    }
    assert scan_recipe.normalize_recipe(recipe)["cook_time"] == "410 minutes"


def test_reviewed_ingredient_text_is_preserved():
    recipe = {
        "title": "Dinner", "description": "", "servings": "4",
        "prep_time": "", "cook_time": "",
        "ingredients": [{
            "raw": "2 cups stir-fry vegetables, thawed", "amount": "2",
            "unit": "Cups", "food": "stir-fry vegetables", "note": "thawed",
        }],
        "steps": [{"order": 9, "text": " Cook. "}], "notes": "",
        "source": "ocr-scan", "book_title": "", "book_author": "", "page_number": "",
    }
    normalized = scan_recipe.normalize_reviewed_recipe(recipe)
    assert normalized["ingredients"][0]["raw"] == "2 cups stir-fry vegetables, thawed"
    assert normalized["ingredients"][0]["unit"] == "Cups"
    assert normalized["steps"] == [{"order": 1, "text": "Cook."}]


def test_explicit_amounts_are_recovered_only_before_review():
    recipe = {
        "title": "Dinner", "description": "", "servings": "4",
        "prep_time": "", "cook_time": "",
        "ingredients": [
            {"raw": "1 LITRE MILK", "amount": "", "unit": "L", "food": "MILK", "note": ""},
            {"raw": "1-2 onions", "amount": "", "unit": "", "food": "onions", "note": ""},
        ],
        "steps": [{"order": 1, "text": "Cook."}], "notes": "",
        "source": "ocr-scan", "book_title": "", "book_author": "", "page_number": "",
    }
    prepared = scan_recipe.prepare_structured_recipe(recipe)
    assert [item["amount"] for item in prepared["ingredients"]] == ["1", "1-2"]

    prepared["ingredients"][0]["amount"] = ""
    reviewed = scan_recipe.normalize_reviewed_recipe(prepared)
    assert reviewed["ingredients"][0]["amount"] == ""


def test_repetitive_keyword_noise_is_rejected():
    text = (
        "Ingredients servings oven minutes butter onion garlic cook heat stir mix salt pepper\n"
        * 8
    )
    assert scan_recipe.ocr_looks_usable(text) == (
        False, "OCR contains too many repeated lines"
    )


def test_remote_ollama_is_blocked_without_explicit_opt_in(monkeypatch):
    monkeypatch.setattr(
        scan_recipe, "OLLAMA_URL", "https://ollama.example.com/api/generate"
    )
    monkeypatch.delenv("OLLAMA_ALLOW_REMOTE", raising=False)
    with patch.object(scan_recipe.requests, "post") as post:
        try:
            scan_recipe.call_ollama("recipe text")
        except RuntimeError as exc:
            assert "non-loopback" in str(exc)
        else:
            raise AssertionError("remote OCR disclosure was allowed")
    post.assert_not_called()
