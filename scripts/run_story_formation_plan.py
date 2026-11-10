"""Run the fixed finite story pilot with the already saved grant only."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    dll = Path(sys.base_prefix) / "Library" / "bin"
    if os.name == "nt" and dll.is_dir():
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ.get("PATH", "")
    from experience_loops.cli import _luna_factory
    from experience_loops.companion_story import evaluate_story
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--seed", type=int, default=13844)
    args = parser.parse_args()
    args.chatgpt_plan, args.chatgpt_plan_link, args.remember_chatgpt_plan = True, False, False
    factory = _luna_factory(args, parser, saved_plan_only=True)
    result = evaluate_story(lambda: factory().with_submission_contract("final_decision_v1"), args.output, seed=args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
