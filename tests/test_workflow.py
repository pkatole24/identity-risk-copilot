from identity_risk_copilot.io_utils import load_json
from identity_risk_copilot.schemas import CopilotRequest
from identity_risk_copilot.config import get_project_root
from identity_risk_copilot.workflow import build_default_copilot


def test_workflow_returns_citation_grounded_response():
    copilot = build_default_copilot()
    payload = load_json(get_project_root() / "data" / "demo_request.json")
    response = copilot.evaluate(CopilotRequest.model_validate(payload))
    assert response.risk_tier.value == "critical"
    assert response.recommended_action.value == "escalate"
    assert response.policy_references
    assert response.explanation
    assert response.ranked_action_proposals
