"""Rebuild the three StudentAid retrieval views from Doc2Dial v1.0.1. Standard library only."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUTPUT = DATA / "knowledge" / "doc2dial_gold" / "studentaid"
LIMITS = {"section_small": (200, 900), "section_medium": (550, 2200), "span_atomic": None}
MAX_BYTES = 128 * 1024 * 1024


def sha256_lf(content: bytes) -> str:
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def read_documents(source: Path, spec: dict) -> dict:
    """Read only the document member of an archive, without extracting files."""
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = [m for m in archive.infolist()
                       if PurePosixPath(m.filename).name == "doc2dial_doc.json"]
            if len(members) != 1 or members[0].file_size > MAX_BYTES:
                raise ValueError("Expected a single doc2dial_doc.json member below 128 MiB")
            payload = archive.read(members[0])
    else:
        if source.stat().st_size > MAX_BYTES:
            raise ValueError("Source exceeds 128 MiB")
        payload = source.read_bytes()
    docs = json.loads(payload)["doc_data"]["studentaid"]
    canonical = json.dumps(docs, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if (len(docs) != spec["documents"] or
            hashlib.sha256(canonical.encode()).hexdigest() != spec["studentaid_sha256_canonical"]):
        raise ValueError("StudentAid source differs from the reference Doc2Dial snapshot")
    return docs


def estimate_tokens(text: str) -> int:
    text, cjk = re.subn(r"[\u4e00-\u9fff]", " ", text)
    words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?", text)
    return cjk + len(words) + len(re.findall(r"[^\w\s]", text)) // 3


def span_order(span: dict) -> tuple:
    key = str(span["id_sp"])
    digits = re.findall(r"\d+", key)
    return int(span.get("start_sp") or 0), int(digits[-1]) if digits else 0, key


def clean(value: str) -> str:
    return " ".join((value or "").split())


def chunks(doc: dict, view: str):
    """Keep the original document order, heading boundaries and source span IDs."""
    doc_id = doc["doc_id"]
    title = doc.get("title") or doc_id
    slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", doc_id.strip().lower()).strip("-")
    section, number = title, 1
    limits = LIMITS[view]
    ids, parts = [], []

    def row():
        content = "\n\n".join(parts)
        return {
            "chunk_id": f"doc2dial_studentaid_{slug}_{view}_{number:04d}",
            "domain": "studentaid", "doc_id": doc_id, "title": title, "section": section,
            "source": f"IBM/doc2dial#{doc_id}", "content": content, "tags": [section, title],
            "chunk_type": "doc2dial_section_span_group", "span_ids": ids,
            "chunk_version": f"{view}_v1", "char_count": len(content),
            "token_count_estimate": estimate_tokens(content),
        }

    spans = doc["spans"]
    for span in sorted(spans.values() if isinstance(spans, dict) else spans, key=span_order):
        text = clean(span.get("text_sp"))
        if not text:
            continue
        heading = str(span.get("tag", "")).lower().startswith("h")
        span_id = str(span.get("id_sp") or "")
        if not heading and not span_id:
            continue
        if parts:
            joined = "\n\n".join([*parts, text])
            if heading or limits is None or len(joined) > limits[1] or estimate_tokens(joined) > limits[0]:
                yield row()
                ids, parts = [], []
                number += 1
        if heading:
            section = clean(span.get("title")) or text
        else:
            ids.append(span_id)
            parts.append(text)
    if parts:
        yield row()


def build(source: Path, output: Path) -> None:
    spec = json.loads((DATA / "manifest.json").read_bytes())["knowledge"]
    docs = read_documents(source, spec)
    pending = {}
    for view in LIMITS:
        reference = spec["views"][view]
        lines = [json.dumps(row, ensure_ascii=False) for doc in docs.values() for row in chunks(doc, view)]
        content = ("\n".join(lines) + "\n").encode()
        if len(lines) != reference["records"] or sha256_lf(content) != reference["sha256_lf"]:
            raise ValueError(f"{view}: rebuilt rows or content differ from the reference")
        path = output / f"chunks_{view}_v1.jsonl"
        if path.exists():
            if sha256_lf(path.read_bytes()) != reference["sha256_lf"]:
                raise ValueError(f"Existing file differs: {path}. Select a new --output directory.")
        else:
            pending[path] = content

    # Validate the entire set before writing. Never replace an existing file.
    output.mkdir(parents=True, exist_ok=True)
    for path, content in pending.items():
        with path.open("xb") as handle:
            handle.write(content)
    print(f"OK  {len(docs)} documents, 3 verified views, {len(pending)} new files in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Doc2Dial ZIP or doc2dial_doc.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination for the three JSONL files")
    args = parser.parse_args()
    try:
        build(args.source, args.output)
    except (OSError, BadZipFile, KeyError, ValueError, TypeError, RuntimeError) as err:
        parser.exit(1, f"ERROR  {err}\n")
