"""Evaluate every submitted case and replay only matching historical evidence."""
from collections import defaultdict
import json
from pathlib import Path

from evaluation import metrics


def _replays(session):
    """Index previously recorded defects. Never transfer results to a related variant."""
    index = defaultdict(list)
    for cid, item in session.regressions.cases.items():
        saved = item["scenario"]
        if item["target"] == session.target.label and "case_fingerprint" in saved:
            index[saved["case_fingerprint"]].append(cid)
    return index


def _record_matching(session, trace, checks, index):
    """One exact target call can retest several rules on that same packet."""
    scenario = trace["scenario"]
    retests = []
    for cid in index.get(scenario.get("case_fingerprint"), []):
        store = session.regressions
        if store.cases[cid]["scenario"] != scenario:
            continue
        outcome = store.outcome(cid, checks, session.contract)
        store.record(cid, outcome, session.run_id, trace["id"])
        entry = {"case_id": cid, "kind": "exact", "outcome": outcome, "trace_id": trace["id"]}
        session.regression_results[cid] = entry
        session.initial.discard(cid)
        retests.append(entry)
    if retests:
        session.regressions.save()
    return retests


def run_benchmark(dataset, target, destination, verifier=None, max_scenarios=12, max_turns=60, history_path=None):
    from qa_agent import QASession, TRACES, write_report, exit_code, file_bug
    if not dataset:
        raise ValueError("Benchmark requires at least one case")
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    batch_size = min(12, max(1, max_scenarios))
    keys = list(dataset)
    batches, traces, codes, outcomes = [], [], [], []
    for offset in range(0, len(keys), batch_size):
        subset = {k: dataset[k] for k in keys[offset:offset + batch_size]}
        session = QASession(target=target, dataset=subset, verifier=verifier,
                            max_scenarios=batch_size, max_turns=max_turns, history_path=history_path)
        session.selected = []  # Never expand a fixed benchmark into unrelated historical work.
        try:
            index = _replays(session)
            for key in subset:
                try:
                    tid = session.run_scenario(key)["trace_id"]
                    session.dispatch("get_trace", {"trace_id": tid})
                    checks = session.dispatch("check_rules", {"trace_id": tid})
                    trace = TRACES[tid]
                    retests = _record_matching(session, trace, checks, index)
                    for finding in checks["violations"]:
                        accepted = file_bug(session, tid, finding["rule"], finding["message"],
                                            finding["message"], finding["span_ids"])
                        if not accepted.get("accepted"):
                            raise ValueError("Evidence could not be recorded for a confirmed finding")
                    result = next((s["output"] for s in trace["spans"] if s["name"] == "diagnosis_output"), {})
                    outcomes.append({
                        "id": key, "completed": checks["completed"],
                        "assessment": result.get("assessment"),
                        "root_cause_span_ids": result.get("root_cause_span_ids", []),
                        "violations": checks["violations"], "retests": retests,
                        "verification": trace.get("verification", {}).get("status", "not_run"),
                    })
                except Exception as exc:
                    session.error = str(exc)
                    session.stop_reason = "execution_failed"
                    break
            session.stop_reason = session.stop_reason or "benchmark_batch_completed"
            session.summary = "Deterministic benchmark of reviewed cases. Target " + target.label
            folder = dest / f"batch-{offset // batch_size + 1:03d}"
            report = write_report(session, folder)
            code = exit_code(session, report)
            codes.append(code)
            batches.append({"report": str(folder / "qa_report.json"), "exit_code": code,
                            "attempted": report["scenarios"]})
            traces.extend(TRACES[t] for t in session.trace_ids)
        finally:
            for tid in session.trace_ids + [session.session_trace_id]:
                TRACES.pop(tid, None)
    attempted = {t["scenario"]["kind"] for t in traces}
    unattempted = sorted(set(dataset) - attempted)
    code = 2 if 2 in codes or unattempted else 1 if 1 in codes else 0
    summary = {"target": target.label, "requested_cases": len(dataset),
               "attempted_cases": len(attempted), "unattempted_cases": unattempted,
               "metrics": metrics(traces), "batches": batches, "cases": outcomes, "exit_code": code}
    (dest / "benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return code
