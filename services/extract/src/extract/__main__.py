"""raw attachments (raw_attachment.v1 + sibling .bin) -> extracted_attachment.v2.

Incremental per attachment, since OCR/PDF extraction is expensive: an attachment is skipped when
an output already exists with the same (schema_version, source_sha256, extractor_version,
patterns_fingerprint()). A changed redaction pattern table forces re-extraction of everything, even
if the bytes didn't change, because a pattern that didn't exist yet could not have redacted an old
output. Failures are never cached (a transient/format bug should not become a permanent skip): they
go to data/extracted/_failed.jsonl and are retried every run until they succeed or are removed
upstream."""
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

from rag_common import ValidationError, check, prune, sweep_tmp, write_atomic
from rag_common.redact import patterns_fingerprint, redact, redact_section

from .formats import (
    ZipBombError,
    extract_docx,
    extract_image,
    extract_pdf,
    extract_plain_text,
    extract_pptx,
    extract_xlsx,
)

EXTRACTOR_VERSION = 3  # v2: title is now redacted (was raw filename) and control-char stripping
# now runs before redaction (was after, letting a NUL-split secret rejoin unredacted). v3: an
# empty PDF page produces no section at all (was a junk "(no extractable text)" placeholder
# section that got embedded and could surface as a search result, per decision 15). Each is an
# output-shape/content change that must force a full re-extract of everything cached under an
# older version, not just newly-seen attachments.
MAX_CHARS = 1_000_000  # per attachment, across all sections combined

log = logging.getLogger("extract")

_ROUTES = {
    "application/pdf": extract_pdf,
    "text/plain": extract_plain_text,
    "text/markdown": extract_plain_text,
    "text/csv": extract_plain_text,
    "image/png": extract_image,
    "image/jpeg": extract_image,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": extract_docx,
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": extract_xlsx,
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": extract_pptx,
}

# Every control character except \t \n \r, which are legitimate whitespace in markdown text.
_CONTROL_CHARS = re.compile(
    "[" + "".join(chr(c) for c in range(0x20) if chr(c) not in "\t\n\r") + "\x7f" + "]"
)


def strip_control_chars(text: str) -> str:
    """Postgres TEXT columns reject NUL bytes outright, and PDF extraction can produce them (plus
    other control characters); strip everything but ordinary whitespace before this text is ever
    written to disk, so downstream stages (chunk, embed) never have to know about this."""
    return _CONTROL_CHARS.sub("", text)


def truncate_sections(sections: list[dict], max_chars: int = MAX_CHARS) -> tuple[list[dict], bool]:
    """Cap total markdown chars across all sections at max_chars. Truncates (does not silently
    drop) the tail once the cap is hit; a section emptied entirely by truncation is dropped since
    extracted_attachment.v2 requires non-empty markdown per section. Returns (sections, truncated)."""
    out, total, truncated = [], 0, False
    for s in sections:
        remaining = max_chars - total
        if remaining <= 0:
            truncated = True
            break
        md = s["markdown"]
        if len(md) > remaining:
            md = md[:remaining]
            truncated = True
        total += len(md)
        if md:
            out.append({**s, "markdown": md})
    return out, truncated


@dataclass
class ExtractResult:
    extracted: int = 0
    failed: int = 0
    skipped: int = 0
    cached: int = 0
    truncated: int = 0


def _load_manifest(path: Path) -> dict[str, int]:
    """{attachment_id: extractor_version}, kept out-of-band since extractor_version is not part of
    extracted_attachment.v2 (a cache-only detail, not something chunk needs to see). A missing or
    corrupt manifest means "assume every cached output is stale", which is always safe."""
    if not path.exists():
        return {}
    try:
        result = json.loads(path.read_text())
    except ValueError:
        log.warning("manifest %s is unreadable, re-extracting everything", path)
        return {}
    if not isinstance(result, dict):
        log.warning("manifest %s is not a JSON object, re-extracting everything", path)
        return {}
    return result


def extract_one(raw: dict, data: bytes) -> tuple[dict, bool]:
    """raw_attachment.v1 record + its bytes -> (extracted_attachment.v2 record, truncated).
    Raises on any failure (unsupported type, zip bomb, timeout, format-library error); the caller
    decides how to record that."""
    media_type = raw["media_type"]
    fn = _ROUTES.get(media_type)
    if fn is None:  # defense in depth: ingest (U2) should already filter to the allow-list
        raise ValueError(f"unsupported media_type {media_type!r}")

    safe_title = redact(strip_control_chars(raw["title"]))[0]
    sections = fn(data, raw["title"])

    redacted_kinds: list[str] = []
    clean_sections = []
    for s in sections:
        # Control-char stripping runs BEFORE redaction: a secret split by an embedded NUL/control
        # byte (a known PDF-extraction artifact) doesn't match any redaction pattern as two separate
        # fragments, but stripping the control char afterward would re-join the fragments into a
        # complete, unredacted secret in the final output. Stripping first means redaction always
        # sees the fully-reassembled text.
        stripped = {
            "markdown": strip_control_chars(s["markdown"]),
            "heading_path": [strip_control_chars(h) for h in s["heading_path"]],
        }
        section, found = redact_section(stripped)
        redacted_kinds += found
        if section["markdown"]:
            clean_sections.append(section)

    clean_sections, truncated = truncate_sections(clean_sections)
    if redacted_kinds:
        log.info("redacted=%d kinds=%s attachment=%s", len(redacted_kinds), sorted(set(redacted_kinds)), raw["id"])
    if truncated:
        log.warning("attachment=%s extracted text truncated at %d chars", raw["id"], MAX_CHARS)

    record = {
        "schema_version": 2,
        "id": raw["id"],
        "page_id": raw["page_id"],
        "title": safe_title,
        "media_type": media_type,
        "version": raw["version"],
        "source_sha256": raw["sha256"],
        "fingerprint": patterns_fingerprint(),
        "truncated": truncated,
        "sections": clean_sections,
    }
    check(record, "extracted_attachment.v2")
    return record, truncated


def run(data_dir: Path) -> ExtractResult:
    raw_dir, out_dir = data_dir / "raw" / "attachments", data_dir / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_tmp(out_dir)
    failed_path = out_dir / "_failed.jsonl"
    manifest_path = out_dir / "_manifest.json"

    r = ExtractResult()
    live: set[str] = set()
    failures: list[dict] = []
    fp = patterns_fingerprint()
    manifest = _load_manifest(manifest_path)

    for f in sorted(raw_dir.glob("att*.json")):
        raw = json.loads(f.read_text())
        check(raw, "raw_attachment.v1")
        out_name = f"{raw['id']}.json"
        out_path = out_dir / out_name
        live.add(out_name)

        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text())
                cached = (
                    existing["schema_version"] == 2
                    and existing["source_sha256"] == raw["sha256"]
                    and existing["fingerprint"] == fp
                    and manifest.get(raw["id"]) == EXTRACTOR_VERSION
                )
                if cached:
                    safe_title = redact(strip_control_chars(raw["title"]))[0]
                    if existing["page_id"] != raw["page_id"] or existing["title"] != safe_title:
                        # Same bytes (source_sha256 unchanged), so the extractor is not re-run,
                        # but the attachment now belongs to a different page_id/title (e.g. moved
                        # to a page with different access): the stored record must follow, or a
                        # cache hit silently keeps serving the old page_id forever, past a permission
                        # change on the new page.
                        existing["page_id"] = raw["page_id"]
                        existing["title"] = safe_title
                        check(existing, "extracted_attachment.v2")
                        write_atomic(out_path, json.dumps(existing, ensure_ascii=False))
                    r.cached += 1
                    continue
            except (KeyError, TypeError, ValueError, UnicodeDecodeError, ValidationError):
                pass  # corrupt/old-shape output (bad UTF-8, non-dict JSON, missing keys), or a
                # rewrite (e.g. a title that strips to empty) that would produce a record violating
                # extracted_attachment.v2: fall through and re-extract from raw bytes instead of
                # writing an invalid record. json.JSONDecodeError is already a ValueError subclass.

        bin_path = f.with_suffix(".bin")
        if not bin_path.exists():
            log.warning("attachment=%s missing sibling %s, skipped", raw["id"], bin_path.name)
            r.skipped += 1
            live.discard(out_name)
            continue
        data = bin_path.read_bytes()

        try:
            record, truncated = extract_one(raw, data)
        except ZipBombError as e:
            # Failed extraction must not leave the old output "live": otherwise a re-extraction
            # forced by a fingerprint/sha256 change that then fails leaves stale (possibly
            # secret-containing) output on disk forever, since prune() only removes what's not live.
            live.discard(out_name)
            failures.append({"id": raw["id"], "title": redact(strip_control_chars(raw["title"]))[0], "reason": type(e).__name__})
            r.failed += 1
            continue
        except Exception as e:  # noqa: BLE001 - any format-library or timeout failure is a per-file failure, not fatal to the run
            live.discard(out_name)
            log.warning("attachment=%s failed: %s", raw["id"], type(e).__name__)
            failures.append({"id": raw["id"], "title": redact(strip_control_chars(raw["title"]))[0], "reason": type(e).__name__})
            r.failed += 1
            continue

        write_atomic(out_path, json.dumps(record, ensure_ascii=False))
        manifest[raw["id"]] = EXTRACTOR_VERSION
        r.extracted += 1
        if truncated:
            r.truncated += 1

    for gone_id in set(manifest) - {name[:-5] for name in live}:
        del manifest[gone_id]
    write_atomic(manifest_path, json.dumps(manifest))
    write_atomic(failed_path, "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in failures))
    removed = prune(out_dir, live, "att*.json")

    log.info(
        "extract extracted=%d failed=%d skipped=%d cached=%d truncated=%d removed=%d",
        r.extracted, r.failed, r.skipped, r.cached, r.truncated, removed,
    )
    return r


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(Path(os.environ.get("DATA_DIR", "data")))
