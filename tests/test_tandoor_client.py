from unittest.mock import patch

import pytest

from tandoor_client import (
    TandoorClient, TandoorUncertainError, build_tandoor_payload,
    normalize_tag_value, parse_amount, parse_minutes, recipe_tags,
)


def recipe():
    return {
        "title": "Roast Dinner",
        "description": "A family roast.",
        "servings": "6-8",
        "prep_time": "1 hour 15 minutes",
        "cook_time": "90 minutes",
        "ingredients": [
            {"raw": "1 1/2 kg chicken", "amount": "1 1/2", "unit": "kg", "food": "chicken", "note": ""},
            {"raw": "salt to taste", "amount": "", "unit": "", "food": "salt", "note": "to taste"},
        ],
        "steps": [{"order": 1, "text": "Heat the oven."}],
        "notes": "Rest before carving.",
        "source": "ocr-scan",
        "book_title": "  Sunday   Food ",
        "book_author": " A.  COOK ",
        "page_number": " 42 ",
    }


def test_tag_normalization_and_required_tag():
    assert normalize_tag_value("  Sunday   FOOD ") == "sunday food"
    assert recipe_tags(recipe()) == [
        {"name": "ocr-scan"},
        {"name": "book:sunday food"},
        {"name": "author:a. cook"},
        {"name": "page:42"},
    ]


def test_time_and_amount_parsing():
    assert parse_minutes("1 hour 15 minutes") == 75
    assert parse_minutes("90 minutes") == 90
    assert parse_minutes("15 minutes + 5 minutes under grill") == 20
    assert parse_minutes("1½ hours") == 90
    assert parse_minutes("1 hour 30") == 90
    assert parse_minutes("45-60 minutes") == 60
    assert parse_amount("1 1/2") == "1.5"
    assert parse_amount("⅓") == "0.333333"
    assert parse_amount("⅛") == "0.125"
    assert parse_amount("1-2") is None
    assert parse_amount("") is None


def test_payload_matches_tandoor_nested_recipe_contract():
    payload = build_tandoor_payload(recipe())
    assert payload["name"] == "Roast Dinner"
    assert payload["servings"] == 6
    assert payload["servings_text"] == "6-8"
    assert payload["working_time"] == 75
    assert payload["waiting_time"] == 90
    assert payload["steps"][0]["ingredients"][0]["amount"] == "1.5"
    assert payload["steps"][0]["ingredients"][1]["amount"] == "0"
    assert payload["steps"][0]["ingredients"][1]["no_amount"] is True
    assert payload["steps"][1]["instruction"] == "Heat the oven."
    assert payload["steps"][2]["name"] == "Notes"


def test_client_uses_bearer_token_and_required_internal_host_header():
    response = type("Response", (), {"ok": True, "json": lambda self: {"id": 123}})()
    with patch("tandoor_client.requests.post", return_value=response) as post:
        result = TandoorClient(
            "http://192.0.2.10:8084", "secret", "recipes.example.com"
        ).create_recipe(recipe())

    assert result == {"id": 123}
    kwargs = post.call_args.kwargs
    assert post.call_args.args[0] == "http://192.0.2.10:8084/api/recipe/"
    assert kwargs["headers"]["Authorization"] == "Bearer secret"
    assert kwargs["headers"]["Host"] == "recipes.example.com"


def test_server_error_is_uncertain_to_prevent_blind_retry():
    response = type(
        "Response", (),
        {"ok": False, "status_code": 503, "text": "upstream failure"},
    )()
    with patch("tandoor_client.requests.post", return_value=response):
        with pytest.raises(TandoorUncertainError):
            TandoorClient("https://recipes.example.com", "secret").create_recipe(recipe())
