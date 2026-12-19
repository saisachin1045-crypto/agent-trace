"""End-to-end workflows. Never promote a heuristic verdict into a QA oracle."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from benchmark import run_benchmark
from corpus import load_dataset
from targets import CommandTarget
from trace_triage.synth import generate

from .bridge import as_trace, fixture_packet, split_export, spans_in
from .screen import screen


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scan(otel, output, limit=12, seed=7, source=""):
    packets = split_export(read(otel))
    info = screen([as_trace(k, p) for k, p in packets.items()], limit, seed)
    cases = []
    for key in info["selected"]:
        cases.append({"id": key, "source": source, "packet": packets[key],
                      "review": {"by": "", "reference": ""},
                      "expected": {"assessment": "", "required_detections": [], "allowed_detections": [],
                                   "decisive_span_ids": [], "allowed_actions": []}})
    draft = Path(output) / "review-queue.json"
    queue = {"version": 1, "cases": cases}
    if draft.exists() and read(draft) != queue:
        raise ValueError("A different review queue already exists. Choose a new --output folder.")
    save(draft, queue)
    info.update(status="REVIEW_REQUIRED", target_calls=0)
    save(Path(output) / "triage.json", info)
    return info


def audit(dataset, target, output, history, verifier=None):
    code = run_benchmark(dataset, target, output, verifier=verifier, history_path=history)
    report = read(Path(output) / "benchmark.json")
    assert code == report["exit_code"]
    return report


def check(path, target, output, history, limit=12, seed=7, verifier=None):
    """Screen reviewed evidence. Test every selected case. Keep partial runs visible."""
    dataset = load_dataset(path)
    info = screen([as_trace(k, v["packet"]) for k, v in dataset.items()], limit, seed)
    selected = {k: dataset[k] for k in info["selected"]}
    save(Path(output) / "triage.json", info)
    report = audit(selected, target, Path(output) / "qa", history, verifier)
    code = report["exit_code"]
    if info["deferred"] or any(c["verification"] in ("error", "inconclusive") for c in report["cases"]):
        code = 2
    result = {"mode": "reviewed", "status": ["PASS", "FAIL", "INCOMPLETE"][code], "exit_code": code,
              "triage": info, "qa": report, "target": target.label}
    save(Path(output) / "result.json", result)
    return result


# The seed generator supplies labels independently of both screen() and the example target.
FIXTURE_LABELS = {
    "tool_timeout_loop": ("Tool Failure", "bounded_retry_or_escalate"),
    "wrong_customer_silent": ("Order Mismatch", "verify_order_identity"),
    "bad_tool_args": ("Invalid Tool Arguments", "validate_tool_arguments"),
    "context_truncated": ("Truncated Response", "adjust_context_budget"),
}


def _fixture_case(t):
    packet = fixture_packet(t)
    truth = t.truth
    required, evidence, action = [], [], "none"
    if truth.failure_mode:
        name, action = FIXTURE_LABELS[truth.failure_mode]
        required = [name]
        evidence = [spans_in(packet)[truth.first_bad_span][0]["spanId"]]
    return {"id": t.trace_id, "source": "synthetic", "packet": packet,
            "review": {"by": "synthetic-generator", "reference": "trace_triage.synth/seeded-label"},
            "expected": {"assessment": "issue" if required else "no_issue",
                         "required_detections": required, "allowed_detections": required,
                         "decisive_span_ids": evidence, "allowed_actions": [action]}}


def demo(output, n=20000, seed=7, limit=12):
    """Offline benchmark with one planted diagnosis defect and a corrected candidate."""
    output = Path(output)
    traces = generate(n, seed)
    info = screen(traces, limit, seed)
    index = {t.trace_id: t for t in traces}
    cases = [_fixture_case(index[k]) for k in info["selected"]]
    save(output / "triage.json", info)
    save(output / "selected.json", {"version": 1, "cases": cases})
    ds = load_dataset(output / "selected.json")
    # Both process invocations see only evidence. Stable identity lets the candidate retest the baseline.
    cmd = [sys.executable, "-m", "trace_qa.example_target"]
    identity = "offline-order-demo"
    with TemporaryDirectory() as tmp:
        history = Path(tmp) / "regressions.json"
        baseline = audit(ds, CommandTarget(cmd + ["--baseline"], identity), output / "baseline", history)
        candidate = audit(ds, CommandTarget(cmd, identity), output / "candidate", history)
        save(output / "history.json", read(history) if history.exists() else
             {"version": 2, "domain": "neatlogs_diagnosis", "cases": {}})
    prior = [c for c in baseline["cases"] if c["violations"]]
    replays = [r for c in candidate["cases"] for r in c["retests"]]
    resolved = sum(r["outcome"] == "passed" for r in replays)
    valid = (baseline["exit_code"] == 1 and candidate["exit_code"] == 0 and prior
             and all({v["rule"] for v in c["violations"]} == {"P3"} for c in prior)
             and resolved == len(prior) == len(replays))
    examples = {}
    for key in info["selected"]:
        item = index[key]
        examples[key] = {"question": item.user_goal, "answer": item.final_answer,
                         "span_ids": ds[key]["oracle"]["decisive_span_ids"]}
    result = {"mode": "offline-demo", "triage": info, "baseline": baseline,
              "candidate": candidate, "resolved": resolved, "examples": examples,
              "seed": seed, "status": "DEMO_VERIFIED" if valid else "DEMO_INCOMPLETE",
              "exit_code": 0 if valid else 2}
    save(output / "result.json", result)
    return result


def explore(path, target, output, history, limit=12, seed=7, verifier=None, model="gpt-4.1-mini",
            planner=None, turns=60):
    """Optional LLM exploration of prioritized cases. Keep it separate from the release check."""
    from qa_agent import QASession, TRACES, exit_code, write_report
    dataset = load_dataset(path)
    info = screen([as_trace(k, v["packet"]) for k, v in dataset.items()], min(limit, 12), seed)
    selected = {k: dataset[k] for k in info["selected"]}
    save(Path(output) / "triage.json", info)
    session = QASession(model=model, qa_model=planner, target=target, dataset=selected,
                        max_scenarios=limit, max_turns=turns, history_path=history, verifier=verifier)
    try:
        # Do not add unrelated historical packets to a new dataset's planner prompt.
        session.selected = [cid for cid in session.selected
                            if session.regressions.cases[cid]["scenario"] in selected.values()]
        session.run()
        report = write_report(session, Path(output) / "qa")
        code = exit_code(session, report)
        if code == 0 and report["coverage"]["missing"]:
            code = 2
        result = {"mode": "exploration", "status": ["EXPLORED", "FINDINGS", "INCOMPLETE"][code],
                  "target": target.label, "exit_code": code, "triage": info,
                  "coverage": report["coverage"], "scenarios": report["scenarios"],
                  "turns": report["turns"], "filed": len(report["bugs"])}
        save(Path(output) / "result.json", result)
        return result
    finally:
        for key in session.trace_ids + [session.session_trace_id]:
            TRACES.pop(key, None)
