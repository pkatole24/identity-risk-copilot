from __future__ import annotations

import argparse
import json
from pathlib import Path

from identity_risk_copilot.io_utils import load_json
from identity_risk_copilot.logging_utils import configure_logging
from identity_risk_copilot.schemas import CopilotRequest
from identity_risk_copilot.workflow import build_default_copilot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Identity Risk Copilot on one request.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/demo_request.json"),
        help="Path to the input request JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    payload = load_json(args.input)
    request = CopilotRequest.model_validate(payload)
    copilot = build_default_copilot()
    response = copilot.evaluate(request)
    print(json.dumps(response.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
