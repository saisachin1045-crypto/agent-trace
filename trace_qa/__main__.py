"""Trace QA Agent: local trace discovery, independent QA and regression replay."""
import argparse
import json
import os
from pathlib import Path
import sys

from qa_agent import Model
from targets import CommandTarget, ReferenceTarget
from verification import FixVerifier

from .pipeline import check, demo, explore, scan, read, save
from .reports import write_summary


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(prog="python -m trace_qa", description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    demo_p = modes.add_parser("demo", help="run a before/after simulation with two local adapters")
    demo_p.add_argument("--n", type=positive, default=20000, help="synthetic trace count")
    scan_p = modes.add_parser("scan", help="prepare a human review queue from an OTLP JSON export")
    scan_p.add_argument("--otel", required=True, type=Path)
    scan_p.add_argument("--source", choices=["synthetic", "production"], default="",
                        help="source declaration for reviewers to confirm")
    check_p = modes.add_parser("check", help="evaluate reviewed cases and replay matching regressions")
    explore_p = modes.add_parser("explore", help="use the four-tool LLM planner on selected reviewed cases")
    explore_p.add_argument("--turns", type=positive, default=60, help="shared harness model limit, max 60")
    for name, cmd in modes.choices.items():
        cmd.add_argument("--output", type=Path, default=Path("reports") / name)
        cmd.add_argument("--limit", type=positive, default=12, help="max selected cases (default 12)")
        cmd.add_argument("--seed", type=int, default=7, help="repeatable local sampling")
    for cmd in (check_p, explore_p):
        cmd.add_argument("--dataset", type=Path, required=True, help="reviewed cases in version 1 format")
        cmd.add_argument("--target", required=True, choices=["example", "command", "reference"])
        cmd.add_argument("--target-id", help="stable identity for a command target")
        cmd.add_argument("--adapter-command", help="JSON array of arguments for a trusted diagnosis process")
        cmd.add_argument("--verifier-command", help="JSON array for a trusted external verifier")
        cmd.add_argument("--model", default="gpt-4.1-mini", help="planner and reference model")
        cmd.add_argument("--history", type=Path, default=Path(".qa/trace-qa-regressions.json"))
    return p


def _target(a):
    if a.mode == "explore" or a.target == "reference":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("The selected LLM mode requires OPENAI_API_KEY")
    if a.target == "command":
        if not a.adapter_command or not a.target_id or not a.target_id.strip():
            raise ValueError("Command target requires --adapter-command and --target-id")
        return CommandTarget(json.loads(a.adapter_command), "command/" + a.target_id)
    if a.adapter_command or a.target_id:
        raise ValueError("Adapter arguments require --target command")
    if a.target == "reference":
        target = ReferenceTarget(Model(a.model))
        target.label = "reference-llm/" + a.model
        return target
    if any(c.get("source") != "synthetic" for c in read(a.dataset)["cases"]):
        raise ValueError("Example target is limited to synthetic fixtures")
    return CommandTarget([sys.executable, "-m", "trace_qa.example_target"], "offline-example")


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        if a.mode == "demo":
            result = demo(a.output, a.n, a.seed, a.limit)
        elif a.mode == "scan":
            result = scan(a.otel, a.output, a.limit, a.seed, a.source)
            print(f"REVIEW_REQUIRED | {len(result['selected'])} of {result['input_count']} traces | 0 target calls")
            print(f"Complete review fields in a copy of {a.output / 'review-queue.json'}")
            return 0
        else:
            paths = {a.dataset.resolve(), a.history.resolve()}
            if paths.intersection((a.output / f).resolve() for f in ("result.json", "triage.json", "summary.md")) or any(
                path.is_relative_to((a.output / "qa").resolve()) for path in paths
            ):
                raise ValueError("Input or history would collide with report files")
            target = _target(a)
            verifier = FixVerifier(json.loads(a.verifier_command)) if a.verifier_command else None
            if a.history.resolve() == a.dataset.resolve():
                raise ValueError("Use separate paths for the dataset and regression history")
            if a.mode == "explore":
                result = explore(a.dataset, target, a.output, a.history, a.limit, a.seed, verifier,
                                 a.model, turns=a.turns)
            else:
                result = check(a.dataset, target, a.output, a.history, a.limit, a.seed, verifier)
        print(write_summary(result, a.output))
        return result["exit_code"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError, IndexError) as exc:
        if a.mode in ("check", "explore"):
            # Prevent a consumer from reusing the last successful result on a setup error.
            try:
                result_path = a.output / "result.json"
                if result_path.resolve() not in {a.dataset.resolve(), a.history.resolve()}:
                    save(result_path, {"mode": a.mode, "status": "INCOMPLETE", "exit_code": 2,
                                       "reason": type(exc).__name__})
            except OSError:
                pass
        print(f"INCOMPLETE | {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
