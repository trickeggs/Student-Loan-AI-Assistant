from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    domain: str
    title: str
    source: str
    content: str
    tags: tuple[str, ...]
    doc_id: str = ""
    span_ids: tuple[str, ...] = ()

    @property
    def search_text(self) -> str:
        tag_text = " ".join(self.tags)
        return f"{self.title}\n{self.content}\n{tag_text}".strip()


def _normalize_tags(payload: object) -> tuple[str, ...]:
    if isinstance(payload, list):
        return tuple(str(item) for item in payload)
    if isinstance(payload, str) and payload.strip():
        return tuple(part.strip() for part in payload.split(",") if part.strip())
    return ()


def _from_row(row: dict[str, object]) -> KnowledgeChunk:
    title = str(row.get("title") or row.get("doc_title") or "Untitled chunk")
    content = str(row.get("content") or row.get("text_sp") or "")
    source = str(row.get("source") or row.get("source_dataset") or "")
    chunk_id = str(row.get("chunk_id") or row.get("sp_id") or row.get("doc_id") or title)
    domain = str(row.get("domain") or "unknown")
    tags = _normalize_tags(row.get("tags") or row.get("tag") or row.get("parent_titles"))
    doc_id = str(row.get("doc_id") or "")
    span_ids = _normalize_tags(row.get("span_ids") or row.get("id_sp"))
    return KnowledgeChunk(
        chunk_id=chunk_id,
        domain=domain,
        title=title,
        source=source,
        content=content,
        tags=tags,
        doc_id=doc_id,
        span_ids=span_ids,
    )


def load_knowledge_chunks(paths: tuple[Path, ...]) -> list[KnowledgeChunk]:
    rows: list[KnowledgeChunk] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                cleaned = line.strip()
                if not cleaned:
                    continue
                parsed = json.loads(cleaned)
                rows.append(_from_row(parsed))
    if not rows:
        raise ValueError(f"No knowledge chunks loaded from: {paths}")
    return rows
