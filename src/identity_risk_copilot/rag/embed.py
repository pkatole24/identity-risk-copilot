from __future__ import annotations

import json
from pathlib import Path

from identity_risk_copilot.config import Settings, get_project_root
from identity_risk_copilot.io_utils import load_json
from identity_risk_copilot.logging_utils import get_logger
from identity_risk_copilot.rag.chunker import chunk_markdown_document
from identity_risk_copilot.rag.vector_store import VectorStore
from identity_risk_copilot.schemas import Action, DocumentChunk, DocumentType, RiskTier, SignalName

logger = get_logger(__name__)


def _normalize_signal_name(raw: str) -> SignalName | None:
    normalized = raw.strip().lower().replace("-", "_")
    mapping = {
        "new_device": SignalName.NEW_DEVICE,
        "is_new_device": SignalName.NEW_DEVICE,
        "new_location": SignalName.NEW_LOCATION,
        "is_new_location": SignalName.NEW_LOCATION,
        "vpn_or_tor": SignalName.VPN_OR_TOR,
        "vpn_or_tor_flag": SignalName.VPN_OR_TOR,
        "anonymous_ip": SignalName.VPN_OR_TOR,
        "impossible_travel": SignalName.IMPOSSIBLE_TRAVEL,
        "impossible_travel_flag": SignalName.IMPOSSIBLE_TRAVEL,
        "failed_attempts": SignalName.FAILED_ATTEMPTS,
        "failed_attempts_before_success": SignalName.FAILED_ATTEMPTS,
        "password_reset_before_login": SignalName.PASSWORD_RESET_BEFORE_LOGIN,
        "mfa_disable_attempt": SignalName.MFA_DISABLE_ATTEMPT,
    }
    return mapping.get(normalized)


def _normalize_action(raw: str) -> Action | None:
    normalized = raw.strip().lower()
    mapping = {
        "allow": Action.ALLOW,
        "require_mfa": Action.REQUIRE_MFA,
        "reauthenticate": Action.REQUIRE_MFA,
        "force_password_reset": Action.FORCE_PASSWORD_RESET,
        "password_reset": Action.FORCE_PASSWORD_RESET,
        "temporary_lock": Action.TEMPORARY_LOCK,
        "lock": Action.TEMPORARY_LOCK,
        "escalate": Action.ESCALATE,
    }
    return mapping.get(normalized)


def _load_policy_chunks_from_markdown(root: Path) -> list[DocumentChunk]:
    policy_dir = root / "data" / "policies"
    chunks: list[DocumentChunk] = []
    for path in sorted(policy_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_type = DocumentType.PLAYBOOK if "playbook" in path.stem else DocumentType.POLICY
        chunks.extend(
            chunk_markdown_document(
                text,
                source=path.stem,
                doc_type=doc_type,
            )
        )
    return chunks


def _resolve_policy_kb_path(settings: Settings, root: Path) -> Path:
    configured = settings.policy_kb_jsonl_path
    if configured.is_absolute():
        return configured
    return (root / configured).resolve()


def _load_policy_chunks_from_jsonl(path: Path) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        row = line.strip()
        if not row:
            continue
        record = json.loads(row)
        text = str(record.get("content", "")).strip()
        if not text:
            continue
        signals = [str(item) for item in record.get("signals", []) if item]
        signal_tags = [
            mapped
            for mapped in (_normalize_signal_name(signal) for signal in signals)
            if mapped is not None
        ]
        candidate_actions = [str(item) for item in record.get("candidate_actions", []) if item]
        action_tags = [
            mapped
            for mapped in (_normalize_action(action) for action in candidate_actions)
            if mapped is not None
        ]
        chunk_id = str(
            record.get("doc_id")
            or record.get("id")
            or f"policy-{idx}"
        )
        source = str(
            record.get("source_name")
            or record.get("publisher")
            or record.get("source_type")
            or "policy_kb"
        )
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                text=text,
                doc_type=DocumentType.POLICY,
                source=source,
                title=record.get("title"),
                url=record.get("url") or record.get("source_url"),
                section=record.get("section"),
                source_type=record.get("source_type"),
                risk_level_hint=record.get("risk_level_hint"),
                retrieval_tags=[str(item) for item in record.get("retrieval_tags", []) if item],
                signals=signals,
                candidate_actions=candidate_actions,
                action_tags=action_tags,
                signal_tags=signal_tags,
            )
        )
    return chunks


def load_seed_chunks(settings: Settings, project_root: Path | None = None) -> list[DocumentChunk]:
    root = project_root or get_project_root()
    case_path = root / "data" / "cases" / "cases.json"

    kb_path = _resolve_policy_kb_path(settings, root)
    if kb_path.exists():
        chunks = _load_policy_chunks_from_jsonl(kb_path)
    else:
        chunks = _load_policy_chunks_from_markdown(root)

    for case in load_json(case_path):
        chunks.append(
            DocumentChunk(
                chunk_id=case["case_id"],
                text=(
                    f"Case summary: {case['summary']} Decision: {case['decision']} "
                    f"Outcome: {case['outcome']}"
                ),
                doc_type=DocumentType.CASE,
                source=case["source"],
                risk_level=RiskTier(case["risk_level"]),
                action_tags=[Action(case["decision"])],
                signal_tags=[SignalName(signal) for signal in case["signals"]],
            )
        )
    return chunks


def build_vector_store(settings: Settings, embedding_provider, project_root: Path | None = None) -> VectorStore:
    root = project_root or get_project_root()
    path_prefix = root / settings.vector_index_path
    existing = VectorStore.load(path_prefix)
    kb_path = _resolve_policy_kb_path(settings, root)
    if existing is not None:
        sample_policy = next(
            (chunk for chunk in existing.chunks if chunk.doc_type in {DocumentType.POLICY, DocumentType.PLAYBOOK}),
            None,
        )
        source_type_values = {
            (chunk.source_type or "").lower()
            for chunk in existing.chunks
            if chunk.doc_type in {DocumentType.POLICY, DocumentType.PLAYBOOK}
        }
        inferred_source = "jsonl_or_mixed"
        if source_type_values == {""}:
            inferred_source = "legacy_markdown_likely"
        logger.warning(
            "Policy KB runtime: index=%s loaded=true kb_path=%s kb_exists=%s fallback_triggered=unknown(index_reused) source_inference=%s sample_policy_chunk_id=%s",
            path_prefix,
            kb_path,
            kb_path.exists(),
            inferred_source,
            sample_policy.chunk_id if sample_policy else "none",
        )
        return existing

    fallback_triggered = not kb_path.exists()
    chunks = load_seed_chunks(settings, root)
    vectors = embedding_provider.embed_texts([chunk.text for chunk in chunks])
    store = VectorStore.from_vectors(vectors, chunks)
    store.persist(path_prefix)
    sample_policy = next(
        (chunk for chunk in chunks if chunk.doc_type in {DocumentType.POLICY, DocumentType.PLAYBOOK}),
        None,
    )
    logger.warning(
        "Policy KB runtime: index=%s loaded=false kb_path=%s kb_exists=%s fallback_triggered=%s sample_policy_chunk_id=%s",
        path_prefix,
        kb_path,
        kb_path.exists(),
        fallback_triggered,
        sample_policy.chunk_id if sample_policy else "none",
    )
    return store
