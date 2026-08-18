# Tandoor Scan Importer

A local, review-first companion service for Tandoor. It photographs one typed
cookbook recipe, extracts text with Tesseract, asks a local Ollama model to
structure only that OCR text, and creates a Tandoor recipe only after explicit
human confirmation.

## Safety model

- Uploaded files are signature-checked before Pillow parses them.
- Decoded dimensions are capped, EXIF/GPS metadata is stripped, and uploads are
  re-encoded as private JPEG files.
- Page orientation, perspective, gentle book curvature and uneven lighting are
  normalized before OCR.
- OCR candidates carry Tesseract confidence and obviously repetitive or
  low-confidence text is rejected.
- Ollama never receives the image.
- OCR text is sent only to a loopback Ollama endpoint unless a trusted remote
  endpoint is explicitly enabled.
- Reviewed values are not heuristically changed during submission.
- CSRF protection and HTTP Basic authentication are mandatory in production.
- Concurrent submissions are serialized; uncertain Tandoor responses are
  blocked from automatic retry.
- Every recipe receives the `ocr-scan` tag. Optional metadata produces
  normalized `book:…`, `author:…` and `page:…` tags.

OCR and language models can still make mistakes. The review screen is a safety
boundary, not a claim of perfect extraction.

## Requirements

- Python 3.10 or newer
- Tesseract with English language data
- A local Ollama endpoint and model
- A Tandoor API token allowed to create recipes

The payload mapping targets Tandoor 2.3.6. Tandoor itself remains outside this
service's security boundary: keep it access-controlled and upgrade it when
practical. The importer's HTML rejection is defense in depth, not a substitute
for maintaining the Tandoor deployment.

Install Python dependencies only in the project virtual environment:

```bash
cd /opt/tandoor-scan-importer
.venv/bin/pip install -r requirements.lock
cp .env.example .env
chmod 600 .env
```

Fill every required value in `.env`. The application returns HTTP 503 instead
of exposing the UI when its password or signing key is missing or still a known
placeholder.

If Tandoor is reachable only through plain HTTP on an explicitly trusted
private network, set `TANDOOR_ALLOW_HTTP=true`. The bearer token is otherwise
required to travel over HTTPS.

`OLLAMA_ALLOW_REMOTE` defaults to false so a configuration mistake cannot send
cookbook text off-host. Enable it only for a network endpoint you control.

Generate a signing key without printing any other environment values:

```bash
.venv/bin/python -c 'import secrets; print(secrets.token_hex(32))'
```

## Serving the web UI

The safe default binds only to `127.0.0.1:8088`, requires secure cookies and
requires HTTPS. Put it behind a TLS reverse proxy on the same host. Set
`IMPORTER_TRUST_PROXY=true` only when that proxy overwrites forwarded headers
and clients cannot connect directly to Gunicorn.

For a short loopback-only development session, HTTP must be enabled explicitly:

```bash
set -a
source .env
set +a
IMPORTER_ALLOW_HTTP=true IMPORTER_COOKIE_SECURE=false \
  .venv/bin/gunicorn --workers 1 --threads 1 --timeout 720 \
  --bind 127.0.0.1:8088 web_app:app
```

The included systemd unit expects a dedicated `tandoor-scan-importer` user and
group, and a data directory owned by that account. Review and adapt its paths
before installation. The repository never creates users, installs, enables or
starts a service automatically.

Drafts contain the canonicalized page photo, OCR text and reviewed recipe JSON.
They are mode `0600` inside a mode `0700` data directory. Remove drafts
according to your own retention policy; there is intentionally no automatic
deletion of recipe records or source images.

## Photo guidance

- Photograph one recipe page, not a two-page spread.
- Keep all page edges visible when practical.
- Use soft, even light and avoid flash glare.
- Hold the camera roughly parallel. Perspective and gentle page bow are
  corrected, but severe folds, motion blur, clipped text and glare cannot be
  reconstructed reliably and should be retaken.

## CLI

The existing CLI remains available and uses the same automatic document
normalization by default:

```bash
.venv/bin/python scan_recipe.py page.jpg \
  --save-ocr out/recipe.txt --save-json out/recipe.json
```

Use an explicit `--psm` value to retain the older single-pass preprocessing
path. `--no-auto-rotate`, `--preprocess` and all save flags remain supported.

## Verification

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q scan_recipe.py tandoor_client.py web_app.py
.venv/bin/pip check
```

Tests mock Ollama and Tandoor submission. They never create a Tandoor recipe.
GitHub Actions additionally audits installed Python dependencies.

Sample cookbook photos and generated output are deliberately ignored because
they may contain copyrighted text, faces, device data or precise GPS metadata.
Use synthetic or appropriately licensed, metadata-free fixtures in public
contributions.

## License

MIT. See [LICENSE](LICENSE).
