# Tandoor Scan Importer

## Purpose

Companion service for Tandoor 2.3.6.

Pipeline:

1. Upload one photo of a typed cookbook recipe page.
2. Extract text locally with OCR.
3. Send OCR text to Ollama for structuring.
4. Validate the structured recipe JSON.
5. Require user review and editing.
6. Create the reviewed recipe through the Tandoor API.

## Environment

- Project path: `/opt/tandoor-scan-importer`
- Python venv: `/opt/tandoor-scan-importer/.venv`
- OCR engine: Tesseract
- Ollama and Tandoor endpoints, virtual-host headers and credentials are
  deployment-specific and must be supplied through the untracked `.env` file.
- Never put private hostnames, addresses, container IDs or hardware inventory in
  tracked files.

## Locked MVP

- One image per recipe.
- Typed cookbook pages only.
- Ollama structures OCR text only.
- Review is mandatory before saving.
- Optional fields: book title, author and page number.
- Always add the Tandoor tag `ocr-scan`.
- Optional tags:
  - `book:<value>`
  - `author:<value>`
  - `page:<value>`
- Tag values must be lowercase, trimmed and have repeated spaces collapsed.

## Recipe schema

Do not change this schema without explaining why:

- title
- description
- servings
- prep_time
- cook_time
- ingredients:
  - raw
  - amount
  - unit
  - food
  - note
- steps:
  - order
  - text
- notes
- source
- book_title
- book_author
- page_number

`source` must be exactly `ocr-scan`.

## Rules

- Inspect existing code before editing.
- Preserve the current working CLI.
- Make small, reviewable changes.
- Keep OCR, LLM structuring, validation, review and Tandoor submission separate.
- Do not delete sample images or output files.
- Never expose or commit credentials.
- Do not modify Ollama, GPU drivers, the hypervisor or the Tandoor deployment.
- Do not install system packages without approval.
- Install Python packages only in `.venv`.
- Run tests and syntax checks after changes.
- Show the files changed and explain each change.
- Never create a Tandoor recipe before explicit review confirmation.
