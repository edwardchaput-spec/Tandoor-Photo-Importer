#!/usr/bin/env python3
"""Mobile-first upload, review, and confirmed Tandoor import UI."""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import uuid
import warnings
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_UN, flock
from pathlib import Path
from urllib.parse import urlparse

from flask import (
    Flask, Response, abort, flash, redirect, render_template, request, send_file,
    session, url_for,
)
from jsonschema import ValidationError
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

from scan_recipe import (
    MAX_IMAGE_PIXELS, call_ollama, format_orientation_diagnostic,
    normalize_reviewed_recipe, ocr_looks_usable, prepare_structured_recipe,
    run_best_ocr, validate_recipe,
)
from tandoor_client import TandoorClient, TandoorError, TandoorUncertainError

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("IMPORTER_DATA_DIR", BASE_DIR / "data"))
ALLOWED_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
PLACEHOLDER_VALUES = {
    "replace-with-a-long-random-value",
    "replace-with-a-strong-password",
}
HTML_MARKUP = re.compile(r"<\s*/?\s*[a-z][^>]*>", re.IGNORECASE)


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("IMPORTER_SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=20 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=env_flag("IMPORTER_COOKIE_SECURE", True),
)
if env_flag("IMPORTER_TRUST_PROXY"):
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.chmod(0o700)


@app.before_request
def optional_basic_auth():
    """Fail closed unless the write-capable UI has safe production settings."""
    if request.endpoint == "health" or app.config.get("TESTING"):
        return None
    password = os.environ.get("IMPORTER_PASSWORD", "")
    secret_key = os.environ.get("IMPORTER_SECRET_KEY", "")
    if (
        not password or password in PLACEHOLDER_VALUES
        or not secret_key or secret_key in PLACEHOLDER_VALUES
    ):
        return Response("Importer authentication is not safely configured", 503)
    if not request.is_secure and not env_flag("IMPORTER_ALLOW_HTTP"):
        return Response("HTTPS is required for the importer", 503)
    auth = request.authorization
    if auth and auth.username and hmac.compare_digest(auth.password or "", password):
        return None
    return Response(
        "Authentication required", 401,
        {"WWW-Authenticate": 'Basic realm="Recipe Scan", charset="UTF-8"'},
    )


@app.after_request
def security_headers(response: Response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' blob:; style-src 'self'; "
        "script-src 'self'; base-uri 'none'; frame-ancestors 'none'",
    )
    if request.endpoint not in {"static", "health"}:
        response.headers["Cache-Control"] = "no-store, private"
    return response


def csrf_token() -> str:
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


app.jinja_env.globals["csrf_token"] = csrf_token


def require_csrf() -> None:
    supplied = request.form.get("csrf_token", "")
    expected = session.get("csrf_token", "")
    if not expected or not hmac.compare_digest(supplied, expected):
        abort(400, "Invalid or expired form token; reload and try again")


def draft_dir(draft_id: str) -> Path:
    try:
        safe_id = str(uuid.UUID(draft_id))
    except ValueError:
        abort(404)
    path = DATA_DIR / safe_id
    if not path.is_dir():
        abort(404)
    return path


def load_draft(draft_id: str) -> tuple[Path, dict]:
    path = draft_dir(draft_id)
    try:
        return path, json.loads((path / "draft.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        abort(404)


def save_draft(path: Path, draft: dict) -> None:
    temp = path / "draft.json.tmp"
    temp.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.chmod(0o600)
    temp.replace(path / "draft.json")


def remove_failed_draft(path: Path) -> None:
    """Remove only files created inside a failed, server-generated draft."""
    if path.parent != DATA_DIR or not path.is_dir():
        return
    for child in path.iterdir():
        if child.is_file():
            child.unlink(missing_ok=True)
    path.rmdir()


@contextmanager
def submission_lock(path: Path):
    lock_path = path / "submit.lock"
    with lock_path.open("a", encoding="utf-8") as lock_file:
        lock_path.chmod(0o600)
        flock(lock_file.fileno(), LOCK_EX)
        try:
            yield
        finally:
            flock(lock_file.fileno(), LOCK_UN)


def upload_signature(path: Path) -> str | None:
    with path.open("rb") as upload_file:
        header = upload_file.read(12)
    if header.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "WEBP"
    return None


def canonicalize_upload(source_path: Path, destination_path: Path) -> None:
    """Validate early, bound decoded pixels, strip metadata, and save one JPEG."""
    signature = upload_signature(source_path)
    if signature not in ALLOWED_FORMATS:
        raise ValueError("Use a JPEG, PNG, or WebP photo")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(source_path) as image:
            if image.format != signature:
                raise ValueError("Image content does not match its file signature")
            width, height = image.size
            if width < 200 or height < 200:
                raise ValueError("The photo is too small for OCR")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"The photo has too many pixels; the limit is {MAX_IMAGE_PIXELS:,}"
                )
            image.verify()
        with Image.open(source_path) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode in {"RGBA", "LA"}:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                image = image.convert("RGB")
            image.save(destination_path, "JPEG", quality=94, optimize=True)
    destination_path.chmod(0o600)


def recipe_from_form() -> dict:
    ingredients = []
    raw_values = request.form.getlist("ingredient_raw")
    amounts = request.form.getlist("ingredient_amount")
    units = request.form.getlist("ingredient_unit")
    foods = request.form.getlist("ingredient_food")
    notes = request.form.getlist("ingredient_note")
    for index, raw in enumerate(raw_values):
        item = {
            "raw": raw.strip(),
            "amount": amounts[index].strip() if index < len(amounts) else "",
            "unit": units[index].strip() if index < len(units) else "",
            "food": foods[index].strip() if index < len(foods) else "",
            "note": notes[index].strip() if index < len(notes) else "",
        }
        if any(item.values()):
            ingredients.append(item)

    steps = [
        {"order": index, "text": text.strip()}
        for index, text in enumerate(request.form.getlist("step_text"), start=1)
        if text.strip()
    ]
    return normalize_reviewed_recipe(
        {
            "title": request.form.get("title", ""),
            "description": request.form.get("description", ""),
            "servings": request.form.get("servings", ""),
            "prep_time": request.form.get("prep_time", ""),
            "cook_time": request.form.get("cook_time", ""),
            "ingredients": ingredients,
            "steps": steps,
            "notes": request.form.get("notes", ""),
            "source": "ocr-scan",
            "book_title": request.form.get("book_title", ""),
            "book_author": request.form.get("book_author", ""),
            "page_number": request.form.get("page_number", ""),
        }
    )


def review_errors(recipe: dict) -> list[str]:
    errors = []
    try:
        validate_recipe(recipe)
    except ValidationError as exc:
        errors.append(f"Recipe data is invalid: {exc.message}")
    if not recipe.get("title"):
        errors.append("Title is required")
    if not recipe.get("ingredients"):
        errors.append("At least one ingredient is required")
    if not recipe.get("steps"):
        errors.append("At least one instruction step is required")
    if len(recipe.get("title", "")) > 128:
        errors.append("Title must be 128 characters or fewer")
    if len(recipe.get("description", "")) > 512:
        errors.append("Description must be 512 characters or fewer")
    if len(recipe.get("ingredients", [])) > 200:
        errors.append("A recipe can contain at most 200 ingredients")
    if len(recipe.get("steps", [])) > 100:
        errors.append("A recipe can contain at most 100 instruction steps")
    for field, label, limit in (
        ("servings", "Servings", 64),
        ("prep_time", "Prep time", 64),
        ("cook_time", "Cook time", 64),
        ("notes", "Notes", 5000),
        ("book_title", "Book title", 128),
        ("book_author", "Book author", 128),
        ("page_number", "Page number", 64),
    ):
        if len(recipe.get(field, "")) > limit:
            errors.append(f"{label} must be {limit} characters or fewer")
    for index, item in enumerate(recipe.get("ingredients", []), start=1):
        if not item.get("raw") and not item.get("food"):
            errors.append(f"Ingredient {index} needs raw text or a food name")
        if len(item.get("raw", "")) > 512:
            errors.append(f"Ingredient {index} original line must be 512 characters or fewer")
        if len(item.get("note", "")) > 256:
            errors.append(f"Ingredient {index} note must be 256 characters or fewer")
        if len(item.get("amount", "")) > 64:
            errors.append(f"Ingredient {index} amount must be 64 characters or fewer")
        if len(item.get("unit", "")) > 128 or len(item.get("food", "")) > 256:
            errors.append(f"Ingredient {index} unit or food name is too long")
    for index, step in enumerate(recipe.get("steps", []), start=1):
        if len(step.get("text", "")) > 5000:
            errors.append(f"Instruction step {index} must be 5000 characters or fewer")
    reviewed_text = [
        str(recipe.get(field, ""))
        for field in (
            "title", "description", "servings", "prep_time", "cook_time",
            "notes", "book_title", "book_author", "page_number",
        )
    ]
    reviewed_text.extend(
        str(item.get(field, ""))
        for item in recipe.get("ingredients", [])
        for field in ("raw", "amount", "unit", "food", "note")
    )
    reviewed_text.extend(str(step.get("text", "")) for step in recipe.get("steps", []))
    if any(HTML_MARKUP.search(value) for value in reviewed_text):
        errors.append("Remove HTML markup before importing")
    return errors


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/scan")
def scan():
    require_csrf()
    upload = request.files.get("photo")
    if not upload or not upload.filename:
        flash("Choose a recipe photo first.", "error")
        return redirect(url_for("index"))

    draft_id = str(uuid.uuid4())
    path = DATA_DIR / draft_id
    path.mkdir(parents=True, exist_ok=False, mode=0o700)
    temp_path = path / "upload"
    try:
        upload.save(temp_path)
    except OSError:
        remove_failed_draft(path)
        flash("The photo could not be saved. Try again.", "error")
        return redirect(url_for("index"))
    image_name = "photo.jpg"
    image_path = path / secure_filename(image_name)
    try:
        canonicalize_upload(temp_path, image_path)
        temp_path.unlink(missing_ok=True)
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:
        remove_failed_draft(path)
        flash(f"That upload is not a supported recipe photo: {exc}", "error")
        return redirect(url_for("index"))

    try:
        ocr_text, diagnostics = run_best_ocr(str(image_path))
        usable, reason = ocr_looks_usable(ocr_text, diagnostics.get("ocr_confidence"))
        if not usable:
            raise ValueError(f"OCR quality check failed: {reason}. Retake the photo in even light.")
        recipe, _ = call_ollama(ocr_text)
        recipe = prepare_structured_recipe(recipe)
        validate_recipe(recipe)
    except Exception as exc:
        remove_failed_draft(path)
        flash(f"The photo could not be structured: {exc}", "error")
        return redirect(url_for("index"))

    save_draft(
        path,
        {
            "id": draft_id,
            "image": image_name,
            "ocr_text": ocr_text,
            "diagnostics": diagnostics,
            "recipe": recipe,
            "submitted": False,
            "submission_state": "draft",
        },
    )
    return redirect(url_for("review", draft_id=draft_id))


@app.get("/draft/<draft_id>")
def review(draft_id: str):
    _, draft = load_draft(draft_id)
    return render_template(
        "review.html", draft=draft, recipe=draft["recipe"],
        orientation=format_orientation_diagnostic(draft["diagnostics"]),
    )


@app.get("/draft/<draft_id>/image")
def draft_image(draft_id: str):
    path, draft = load_draft(draft_id)
    return send_file(path / draft["image"], max_age=3600)


@app.post("/draft/<draft_id>/save")
def save_review(draft_id: str):
    require_csrf()
    path, draft = load_draft(draft_id)
    if draft.get("submitted"):
        flash("An imported draft can no longer be edited.", "error")
        return redirect(url_for("review", draft_id=draft_id))
    recipe = recipe_from_form()
    errors = review_errors(recipe)
    if errors:
        for error in errors:
            flash(error, "error")
    else:
        draft["recipe"] = recipe
        save_draft(path, draft)
        flash("Draft saved. Nothing was sent to Tandoor.", "success")
    return redirect(url_for("review", draft_id=draft_id))


@app.post("/draft/<draft_id>/delete")
def delete_draft(draft_id: str):
    require_csrf()
    path = draft_dir(draft_id)
    with submission_lock(path):
        _, draft = load_draft(draft_id)
        if draft.get("submission_state") == "submitting":
            flash("A draft cannot be deleted while submission is in progress.", "error")
            return redirect(url_for("review", draft_id=draft_id))
        remove_failed_draft(path)
    flash("Draft photo, OCR text, and review data were deleted.", "success")
    return redirect(url_for("index"))


@app.post("/draft/<draft_id>/resolve")
def resolve_uncertain_submission(draft_id: str):
    require_csrf()
    path = draft_dir(draft_id)
    with submission_lock(path):
        _, draft = load_draft(draft_id)
        if draft.get("submission_state") != "uncertain":
            abort(409, "This draft does not have an uncertain submission")
        if request.form.get("verified_absent") != "yes":
            flash("Confirm that you checked Tandoor and found no matching recipe.", "error")
            return redirect(url_for("review", draft_id=draft_id))
        draft["submission_state"] = "draft"
        save_draft(path, draft)
    flash("The import block was cleared. Review again before importing.", "success")
    return redirect(url_for("review", draft_id=draft_id))


@app.post("/draft/<draft_id>/submit")
def submit(draft_id: str):
    require_csrf()
    path = draft_dir(draft_id)
    with submission_lock(path):
        _, draft = load_draft(draft_id)
        state = draft.get("submission_state", "submitted" if draft.get("submitted") else "draft")
        if state == "submitted":
            flash("This draft was already imported; duplicate submission was blocked.", "error")
            return redirect(url_for("review", draft_id=draft_id))
        if state in {"submitting", "uncertain"}:
            flash(
                "This draft has an unresolved import attempt. Verify whether it exists "
                "in Tandoor before retrying.",
                "error",
            )
            return redirect(url_for("review", draft_id=draft_id))

        recipe = recipe_from_form()
        errors = review_errors(recipe)
        if request.form.get("review_confirmed") != "yes":
            errors.append("Confirm that you reviewed every field before importing")
        if errors:
            draft["recipe"] = recipe
            save_draft(path, draft)
            for error in errors:
                flash(error, "error")
            return redirect(url_for("review", draft_id=draft_id))

        tandoor_url = os.environ.get("TANDOOR_URL", "")
        if (
            urlparse(tandoor_url).scheme == "http"
            and not env_flag("TANDOOR_ALLOW_HTTP")
        ):
            flash(
                "TANDOOR_URL uses plain HTTP. Set TANDOOR_ALLOW_HTTP=true only "
                "for an explicitly trusted private network.",
                "error",
            )
            return redirect(url_for("review", draft_id=draft_id))

        draft["recipe"] = recipe
        draft["submission_state"] = "submitting"
        save_draft(path, draft)
        client = TandoorClient(
            tandoor_url,
            os.environ.get("TANDOOR_TOKEN", ""),
            os.environ.get("TANDOOR_HOST_HEADER", ""),
        )
        try:
            result = client.create_recipe(recipe)
        except TandoorUncertainError as exc:
            draft["submission_state"] = "uncertain"
            save_draft(path, draft)
            flash(str(exc), "error")
            return redirect(url_for("review", draft_id=draft_id))
        except TandoorError as exc:
            draft["submission_state"] = "draft"
            save_draft(path, draft)
            flash(str(exc), "error")
            return redirect(url_for("review", draft_id=draft_id))
        except Exception:
            app.logger.exception("Unexpected error during Tandoor submission")
            draft["submission_state"] = "uncertain"
            save_draft(path, draft)
            flash(
                "The import ended unexpectedly and may have reached Tandoor. "
                "Verify there before retrying.",
                "error",
            )
            return redirect(url_for("review", draft_id=draft_id))

        draft["submitted"] = True
        draft["submission_state"] = "submitted"
        draft["tandoor_recipe_id"] = result["id"]
        save_draft(path, draft)
        public_url = os.environ.get("TANDOOR_PUBLIC_URL", "").rstrip("/")
        if urlparse(public_url).scheme not in {"http", "https"}:
            public_url = ""
        return render_template(
            "success.html", recipe=recipe, result=result, tandoor_public_url=public_url,
        )


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host=os.environ.get("IMPORTER_HOST", "127.0.0.1"), port=int(os.environ.get("IMPORTER_PORT", "8088")))
