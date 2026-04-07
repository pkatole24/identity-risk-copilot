from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from identity_risk_copilot.config import get_project_root
from identity_risk_copilot.io_utils import save_json
from identity_risk_copilot.schemas import Action, CopilotResponse


def save_analyst_override(
    response: CopilotResponse,
    override_action: Action,
    project_root: Path | None = None,
) -> Path:
    root = project_root or get_project_root()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / "data" / "overrides" / f"override-{timestamp}.json"
    payload = response.model_dump(mode="json")
    payload["analyst_override"] = override_action.value
    save_json(destination, payload)
    return destination

