"""Tandoor 2.3.6 recipe payload mapping and API client."""

from __future__ import annotations

import re
from fractions import Fraction
from urllib.parse import urlparse

import requests


class TandoorError(RuntimeError):
    """A safe, user-facing Tandoor API error."""


class TandoorUncertainError(TandoorError):
    """The request may have reached Tandoor, so retrying could duplicate it."""


UNICODE_FRACTIONS = {
    "⅐": "1/7", "⅑": "1/9", "⅒": "1/10", "⅓": "1/3", "⅔": "2/3",
    "¼": "1/4", "¾": "3/4", "⅕": "1/5", "⅖": "2/5", "⅗": "3/5",
    "⅘": "4/5", "⅙": "1/6", "⅚": "5/6", "⅛": "1/8", "⅜": "3/8",
    "⅝": "5/8", "⅞": "7/8", "½": "1/2",
}
NUMBER_PATTERN = r"(?:\d+(?:\.\d+)?(?:\s+\d+/\d+)?|\d+/\d+)"


def expand_unicode_fractions(value: str) -> str:
    parts = []
    for character in value:
        replacement = UNICODE_FRACTIONS.get(character)
        if replacement is None:
            parts.append(character)
            continue
        if parts and parts[-1] and parts[-1][-1].isdigit():
            parts.append(" ")
        parts.append(replacement)
    return "".join(parts)


def parse_number(value: str) -> Fraction:
    return sum((Fraction(part) for part in value.split()), start=Fraction(0))


def normalize_tag_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def recipe_tags(recipe: dict) -> list[dict[str, str]]:
    names = ["ocr-scan"]
    for prefix, key in (
        ("book", "book_title"),
        ("author", "book_author"),
        ("page", "page_number"),
    ):
        value = normalize_tag_value(str(recipe.get(key, "")))
        if value:
            names.append(f"{prefix}:{value}")
    return [{"name": name} for name in names]


def parse_minutes(value: str) -> int:
    value = expand_unicode_fractions(value).strip().lower()
    if not value:
        return 0

    # A scalar API field cannot preserve a time range. Use the conservative
    # upper duration while keeping the reviewed range in the recipe text.
    range_match = re.search(
        rf"({NUMBER_PATTERN})\s*[-–—]\s*({NUMBER_PATTERN})\s*"
        r"(hours?|hrs?|h|minutes?|mins?|m)\b",
        value,
    )
    if range_match:
        high = max(parse_number(range_match.group(1)), parse_number(range_match.group(2)))
        unit = range_match.group(3)
        return round(float(high) * 60) if unit.startswith("h") else round(float(high))

    hours = re.findall(rf"({NUMBER_PATTERN})\s*(?:hours?|hrs?|h)\b", value)
    minutes = re.findall(rf"({NUMBER_PATTERN})\s*(?:minutes?|mins?|m)\b", value)
    total = sum((parse_number(number) for number in hours), start=Fraction(0)) * 60
    total += sum((parse_number(number) for number in minutes), start=Fraction(0))

    # Cookbook shorthand often writes "1 hour 30" without repeating minutes.
    if hours and not minutes:
        trailing = re.search(r"(?:hours?|hrs?|h)\s*(?:and\s*)?(\d+)\s*$", value)
        if trailing:
            total += int(trailing.group(1))
    if not hours and not minutes:
        match = re.fullmatch(NUMBER_PATTERN, value)
        return round(float(parse_number(match.group()))) if match else 0
    return round(float(total))


def parse_servings(value: str) -> int:
    match = re.search(r"\d+", value)
    return max(1, int(match.group())) if match else 1


def parse_amount(value: str) -> str | None:
    """Convert common OCR fractions to a decimal string Tandoor accepts."""
    value = expand_unicode_fractions(value).strip()
    if not value:
        return None
    if re.fullmatch(rf"{NUMBER_PATTERN}\s*[-–—]\s*{NUMBER_PATTERN}", value):
        return None
    if not re.fullmatch(NUMBER_PATTERN, value):
        return None
    try:
        amount = parse_number(value)
        return str(round(float(amount), 6)).rstrip("0").rstrip(".")
    except (ValueError, ZeroDivisionError):
        return None


def build_tandoor_payload(recipe: dict) -> dict:
    ingredients = []
    for order, item in enumerate(recipe.get("ingredients", [])):
        raw = str(item.get("raw", "")).strip()
        food = str(item.get("food", "")).strip()
        unit = str(item.get("unit", "")).strip()
        amount = parse_amount(str(item.get("amount", "")))
        ingredients.append(
            {
                "food": {"name": food} if food else None,
                "unit": {"name": unit} if unit else None,
                "amount": amount or "0",
                "note": str(item.get("note", "")).strip(),
                "order": order,
                "no_amount": amount is None,
                "original_text": raw,
            }
        )

    steps = [{"name": "", "instruction": "", "ingredients": ingredients, "order": 0}]
    for index, step in enumerate(recipe.get("steps", []), start=1):
        steps.append(
            {
                "name": "",
                "instruction": str(step.get("text", "")).strip(),
                "ingredients": [],
                "order": index,
            }
        )
    notes = str(recipe.get("notes", "")).strip()
    if notes:
        steps.append(
            {
                "name": "Notes",
                "instruction": notes,
                "ingredients": [],
                "order": len(steps),
            }
        )

    servings_text = str(recipe.get("servings", "")).strip()
    return {
        "name": str(recipe.get("title", "")).strip(),
        "description": str(recipe.get("description", "")).strip(),
        "servings": parse_servings(servings_text),
        "servings_text": servings_text,
        "working_time": parse_minutes(str(recipe.get("prep_time", ""))),
        "waiting_time": parse_minutes(str(recipe.get("cook_time", ""))),
        "source_url": None,
        "keywords": recipe_tags(recipe),
        "steps": steps,
        "show_ingredient_overview": True,
    }


class TandoorClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        host_header: str = "",
        timeout: tuple[int, int] = (10, 60),
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self.host_header = host_header.strip()
        self.timeout = timeout

    def create_recipe(self, recipe: dict) -> dict:
        if not self.token:
            raise TandoorError("TANDOOR_TOKEN is not configured")
        parsed_url = urlparse(self.base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
            raise TandoorError("TANDOOR_URL must be a complete HTTP or HTTPS URL")
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.host_header:
            headers["Host"] = self.host_header
        try:
            response = requests.post(
                f"{self.base_url}/api/recipe/",
                json=build_tandoor_payload(recipe),
                headers=headers,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise TandoorUncertainError(
                "The Tandoor request did not complete. It may have created the recipe; "
                "verify in Tandoor before retrying."
            ) from exc
        if not response.ok:
            detail = response.text[:500].strip()
            error_type = (
                TandoorError if 400 <= response.status_code < 500
                else TandoorUncertainError
            )
            raise error_type(
                f"Tandoor rejected the recipe (HTTP {response.status_code}): {detail}"
            )
        try:
            result = response.json()
        except ValueError as exc:
            raise TandoorUncertainError(
                "Tandoor accepted the request but returned an unreadable response. "
                "Verify in Tandoor before retrying."
            ) from exc
        if not isinstance(result, dict) or not result.get("id"):
            raise TandoorUncertainError(
                "Tandoor accepted the request without a recipe ID. "
                "Verify in Tandoor before retrying."
            )
        return result
