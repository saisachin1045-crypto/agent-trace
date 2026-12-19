"""Heuristics prioritize review. Only independent expectations can support a QA result."""
from dataclasses import asdict, replace
import random
import re

from trace_triage.judge import Verdict
from trace_triage.pipeline import run
from trace_triage.fingerprint import shape_key


class SignalJudge:
    """Cheap evidence checks for prioritization. No labels, randomness or API calls."""
    tier = "local-rules"

    def __init__(self):
        self.verdicts = {}
        self.draws = []

    def judge(self, trace):
        if trace.truth is not None:
            raise ValueError("Screening received synthetic labels")
        tid = trace.trace_id
        self.draws.append(tid)
        if tid not in self.verdicts:
            self.verdicts[tid] = self._inspect(trace)
        return self.verdicts[tid]

    def _inspect(self, trace):
        def failure(reason, index):
            return Verdict(False, reason, index, tier=self.tier)
        for i, s in enumerate(trace.spans):
            if not s.args_valid:
                return failure("bad_tool_args", i)
            if s.finish_reason in {"length", "max_tokens"}:
                return failure("context_truncated", i)
        for i, s in enumerate(trace.spans):
            if s.status == "ok":
                continue
            later = [x for x in trace.spans[i + 1:] if x.kind == s.kind and x.name == s.name]
            if s.kind == "tool" and any(x.status == "ok" and x.args_hash == s.args_hash for x in later):
                continue
            if s.status == "timeout" and sum(
                x.status == "timeout" and x.args_hash == s.args_hash for x in later
            ) >= 2:
                return failure("tool_timeout_loop", i)
            return failure("error_span", i)
        asked = re.search(r"\border\s+#?(\d+)\b", trace.user_goal, re.I)
        answered = re.search(r"\border\s+#?(\d+)\b", trace.final_answer or "", re.I)
        if asked and answered and asked.group(1) != answered.group(1):
            index = next((i for i, s in enumerate(trace.spans) if s.name == "get_order"), None)
            return failure("wrong_customer_silent", index)
        if trace.final_answer is None:
            return failure("no_final_answer", None)
        return Verdict(True, tier=self.tier)


def screen(traces, limit, seed=7):
    """Select distinct cases by incident, clean audit, comparison and signal diversity."""
    if not traces or limit < 1:
        raise ValueError("Need traces and a positive selection limit")
    ordered = sorted((replace(t, truth=None) for t in traces), key=lambda t: (t.ts, t.trace_id))
    by_id = {t.trace_id: t for t in ordered}
    if len(by_id) != len(ordered):
        raise ValueError("Duplicate screening ID")
    judge = SignalJudge()
    result = run(ordered, judge, top_n=min(50, limit), seed=seed, min_rate=0, min_failures=1,
                 audit_n=1000, exact_label_rate=1.0)
    selected = {}
    incidents = []

    def pick(key, reason):
        if key is not None and len(selected) < limit:
            selected.setdefault(key, reason)

    for item in result.incidents:
        key = item.contrast.failing_id
        pick(key, item.failure_class)
        e = item.estimate
        incidents.append({"rank": item.rank, "signal": item.failure_class, "case": key,
                          "cluster_size": e.size, "cluster_samples": e.judged,
                          "estimated_flagged_outcomes": round(e.est_failures),
                          "rate_interval": [e.lo, e.hi],
                          "association": asdict(item.slices[0]) if item.slices else None,
                          "change": asdict(item.changepoint) if item.changepoint else None,
                          "comparison": item.contrast.passing_id,
                          "first_divergence": item.contrast.first_divergence})
    # A clean-pool hit can be absent from the ranked clusters. Never discard all such hits.
    audit_keys = judge.draws[-result.audit.judged:] if result.audit.judged else []
    for key in audit_keys:
        if not judge.verdicts[key].goal_met:
            pick(key, "audit_hit")
            break
    for item in result.incidents:
        pick(item.contrast.passing_id, "matched_control")
    rng = random.Random(seed)
    clean = [k for k in by_id if not result.flags[k]]
    for key in rng.sample(clean, min(len(clean), max(1, limit // 5))):
        pick(key, "clean_audit")
    # Include distinct weaker signals (including recovered retries) before filling spare slots.
    for key, flags in result.flags.items():
        if "retry" in flags and key in judge.verdicts and judge.verdicts[key].goal_met:
            pick(key, "retry_control")
            break
    seen = set()
    for key, flags in result.flags.items():
        bucket = (shape_key(by_id[key]), flags)
        if flags and bucket not in seen:
            pick(key, "flagged_example")
            seen.add(bucket)
    pool = [k for k in by_id if k not in selected]
    for key in rng.sample(pool, min(len(pool), limit - len(selected))):
        pick(key, "coverage_sample")
    return {
        "input_count": len(ordered), "flagged_count": result.n_flagged,
        "cluster_count": len(result.clusters), "screened_unique": len(judge.verdicts),
        "sample_draws": result.judged, "clean_audit": asdict(result.audit),
        "incidents": incidents, "selected": selected, "deferred": len(ordered) - len(selected),
        "signals": {k: sorted(result.flags[k]) for k in selected},
        "method": "Local rules and stratified sampling. Counts estimate signals, not confirmed bugs.",
    }
