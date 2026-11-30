"""Run the MAS from a JSON input; python -m multiagent.cli --offline."""
import argparse
import json
from pathlib import Path
from config.paths import DEEP_LEARNING, REPORTS
from multiagent.coordinator import CoordinatorAgent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEEP_LEARNING / "data/sample_patient.json")
    parser.add_argument("--question", default="")
    parser.add_argument("--offline", action="store_true", help="Disable knowledge retrieval explicitly.")
    parser.add_argument("--output", type=Path, default=REPORTS / "multiagent/latest_report.json")
    args = parser.parse_args()
    sample = json.loads(args.file.read_text(encoding="utf-8-sig"))
    features = sample.get("features", sample)
    result = CoordinatorAgent().run({"features": features, "question": args.question,
                                     "knowledge_enabled": not args.offline})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"request_id": result["request_id"], "status": result["status"],
                      "summary": result["explanation"]["summary"], "report": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
