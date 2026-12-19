"""Use the combined reviewed-data gate in CI. Preserve the legacy planner launcher."""
import json
import os
import subprocess
import sys


def summary(message):
    print(message, flush=True)
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(message + "\n")


def main():
    strict = os.getenv("QA_REQUIRE_TARGET") == "1"
    event = {}
    if os.getenv("GITHUB_EVENT_PATH"):
        with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
            event = json.load(f)
    mode = event.get("inputs", {}).get("target", "command")
    reviewed = os.getenv("QA_DATASET")
    reason = None
    if mode not in ("command", "reference"):
        reason = "Unknown target."
    elif mode == "command" and (not os.getenv("NEATLOGS_ADAPTER_COMMAND") or not os.getenv("NEATLOGS_TARGET_ID")):
        reason = "A real NeatLogs runner adapter is not configured; no deployed-agent QA was run."
    elif strict and not reviewed:
        reason = "Set QA_DATASET to an independently reviewed dataset for this check."
    elif (mode == "reference" or not reviewed) and not os.getenv("OPENAI_API_KEY"):
        reason = "Missing OPENAI_API_KEY for the selected LLM mode."
    if reason:
        summary(("## Diagnosis QA incomplete\n" if strict else "## Diagnosis QA skipped\n") + reason)
        return 2 if strict else 0
    if reviewed:
        args = [sys.executable, "-m", "trace_qa", "check", "--dataset", reviewed, "--target", mode,
                "--limit", os.getenv("QA_LIMIT") or "12", "--history", ".qa/regressions.json"]
    else:
        args = [sys.executable, "qa_agent.py", "--target", mode]
    if mode == "command":
        args += ["--adapter-command", os.environ["NEATLOGS_ADAPTER_COMMAND"],
                 "--target-id", os.environ["NEATLOGS_TARGET_ID"]]
    if os.getenv("QA_VERIFIER_COMMAND"):
        args += ["--verifier-command", os.environ["QA_VERIFIER_COMMAND"]]
    code = subprocess.call(args)
    status = {0: "passed", 1: "findings"}.get(code, "incomplete")
    name = "Command adapter" if mode == "command" else "Standalone reference model"
    summary(f"## {name} QA — {status}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
