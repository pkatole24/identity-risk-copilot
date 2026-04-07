from __future__ import annotations

from itertools import count

from identity_risk_copilot.schemas import Action, DocumentChunk, DocumentType, RiskTier, SignalName


def chunk_markdown_document(
    text: str,
    *,
    source: str,
    doc_type: DocumentType,
    risk_level: RiskTier | None = None,
    action_tags: list[Action] | None = None,
    signal_tags: list[SignalName] | None = None,
    max_words: int = 140,
) -> list[DocumentChunk]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    chunks: list[DocumentChunk] = []
    current_words: list[str] = []
    counter = count(1)

    for paragraph in paragraphs:
        words = paragraph.split()
        if current_words and len(current_words) + len(words) > max_words:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}-{next(counter)}",
                    text=" ".join(current_words),
                    doc_type=doc_type,
                    source=source,
                    risk_level=risk_level,
                    action_tags=action_tags or [],
                    signal_tags=signal_tags or [],
                )
            )
            current_words = []
        current_words.extend(words)

    if current_words:
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source}-{next(counter)}",
                text=" ".join(current_words),
                doc_type=doc_type,
                source=source,
                risk_level=risk_level,
                action_tags=action_tags or [],
                signal_tags=signal_tags or [],
            )
        )

    return chunks

