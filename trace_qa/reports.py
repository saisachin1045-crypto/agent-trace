"""Small local reports, with a self-contained HTML walkthrough for synthetic demos."""
from html import escape
from pathlib import Path
from string import Template


SIGNALS = {
    "tool_timeout_loop": "Repeated tool timeout", "wrong_customer_silent": "Wrong order returned",
    "bad_tool_args": "Invalid tool arguments", "context_truncated": "Truncated response",
    "error_span": "Error in a span", "no_final_answer": "No final answer",
    "clean_audit": "Unflagged sample", "flagged_example": "Flagged example",
    "audit_hit": "Unflagged audit finding", "matched_control": "Comparison case",
    "coverage_sample": "Additional sample", "retry_control": "Recovered retry",
}


def _safe(value):
    return escape(str(value), quote=True)


def _status(case):
    if not case or not case["completed"]:
        return "Incomplete"
    if case["violations"]:
        return ", ".join(sorted({x["rule"] for x in case["violations"]}))
    if case["verification"] in {"error", "inconclusive"}:
        return "Incomplete"
    return "Pass"


def _fmt_result(case):
    text = _status(case)
    color = "good" if text == "Pass" else "warn"
    return f'<b class="{color}">{_safe(text)}</b>'


def _labels(rows):
    return {r["id"]: r for r in rows["cases"]}


def _demo_html(r):
    info = r["triage"]
    before, after = _labels(r["baseline"]), _labels(r["candidate"])
    selected = info["selected"]
    broken = [k for k in selected if before.get(k, {}).get("violations")]
    hit = broken[0] if broken else next(iter(selected))
    ex = r["examples"][hit]
    row = after.get(hit, {})
    left = ", ".join(before.get(hit, {}).get("root_cause_span_ids", [])) or "Missing"
    right = ", ".join(row.get("root_cause_span_ids", [])) or "Missing"
    verified = r["status"] == "DEMO_VERIFIED"
    signals = []
    highest = max([i["estimated_flagged_outcomes"] for i in info["incidents"]] + [1])
    for item in info["incidents"]:
        x = item["association"]
        size = item["estimated_flagged_outcomes"]
        label = SIGNALS.get(item["signal"], item["signal"])
        dim = {"input_len": "Input size", "prompt_version": "Prompt", "deploy": "Release"}
        detail = f'{dim.get(x["dim"], x["dim"])} {x["value"]}' if x else "No clear association"
        signals.append(f"""<div class="signal">
        <div class="row"><strong>{_safe(label)}</strong><b>{size:,}</b></div>
        <div class="bar"><i style="width:{100 * size / highest:.2f}%"></i></div>
        <div class="row small"><span>{_safe(detail)}</span><span>{item['cluster_samples']:,} sampled</span></div>
        </div>""")
    case_rows = []
    for k in sorted(selected, key=lambda k: k not in broken):
        d = r["examples"][k]
        c = after.get(k, {})
        ids = ", ".join(c.get("root_cause_span_ids", [])) or "None"
        retests = ", ".join(v["outcome"] for v in c.get("retests", [])) or "Control or first pass"
        case_rows.append(f"""<details><summary><span>{_safe(SIGNALS.get(selected[k], selected[k]))}
        <code>{_safe(k)}</code></span>{_fmt_result(before.get(k))}{_fmt_result(c)}</summary>
        <div class="extra"><p><strong>Request</strong> {_safe(d['question'])}</p>
        <p><strong>Agent reply</strong> {_safe(d['answer'] or 'No answer recorded')}</p>
        <p><strong>Candidate evidence</strong> <code>{_safe(ids)}</code></p>
        <p><strong>Exact replay</strong> {_safe(retests)}</p></div></details>""")
    template = Template(Path(__file__).with_name("demo.html").read_text(encoding="utf-8"))
    return template.substitute(
        state="Replay verified" if verified else "Replay incomplete",
        tone="good" if verified else "warn", seed=r["seed"], traces=f"{info['input_count']:,}",
        clusters=info["cluster_count"], unique=f"{info['screened_unique']:,}",
        selected=len(selected), alerts=f"{info['flagged_count']:,}",
        mode_count=len(info["incidents"]), replayed=r["resolved"],
        passed=sum(_status(c) == "Pass" for c in after.values()),
        before_pass=sum(_status(c) == "Pass" for c in before.values()),
        title="The diagnosis missed a key piece of evidence" if broken else "No planted defect reproduced",
        explainer=("The baseline recognized an order mismatch but omitted the lookup span from its root cause. "
                   "The candidate supplied that span on the same input." if verified else
                   "The run did not complete the expected before-and-after replay. See the case results below."),
        example=_safe(hit), request=_safe(ex["question"]), answer=_safe(ex["answer"] or "No answer"),
        prior=_safe(left), current=_safe(right), before_label=_fmt_result(before.get(hit)),
        candidate_label=_fmt_result(after.get(hit)), signals="".join(signals),
        cases="".join(case_rows), audit_hit=info["clean_audit"]["failures"],
        audited=f"{info['clean_audit']['judged']:,}",
    )


def write_summary(r, output):
    folder = Path(output)
    info = r["triage"]
    title = f"{r['status']} | {info['input_count']:,} traces | {len(info['selected'])} selected"
    if r.get("target"):
        title += " | " + r["target"]
    lines = ["# Trace QA Agent", "", title, "",
             f"{info['cluster_count']} clusters. {info['screened_unique']:,} unique traces inspected by local rules. "
             f"{info['deferred']:,} cases outside this selection.", "", "## Prioritized signals", ""]
    for item in info["incidents"]:
        name = SIGNALS.get(item["signal"], item["signal"])
        lines.append(f"- {name} — {item['estimated_flagged_outcomes']:,} estimated in the cluster. "
                     f"Example `{item['case']}`.")
    lines += ["", info["method"], ""]
    if r["mode"] == "offline-demo":
        old, new = _labels(r["baseline"]), _labels(r["candidate"])
        title += f" | {r['resolved']} exact retests passed"
        lines += ["## Offline regression demo", "",
                  f"{r['resolved']} exact retests passed using two versions of a local example adapter.",
                  "All data is synthetic. No production runner, paid model or application fix was tested.", "",
                  "| Case | Selection | Baseline | Candidate |", "|---|---|---|---|"]
        for key, reason in info["selected"].items():
            lines.append(f"| {key} | {SIGNALS.get(reason, reason)} | {_status(old.get(key))} | {_status(new.get(key))} |")
        (folder / "report.html").write_text(_demo_html(r), encoding="utf-8")
    elif r["mode"] == "reviewed":
        qa = r["qa"]
        title += f" | {qa['attempted_cases']} attempted | {info['deferred']} deferred"
        lines += ["## Reviewed diagnosis checks", "", f"Target `{r['target']}`", "",
                  "| Case | Diagnosis QA | Fix verification | Exact retests |", "|---|---|---|---|"]
        for row in qa["cases"]:
            state = ", ".join(x["outcome"] for x in row["retests"]) or "—"
            lines.append(f"| {row['id']} | {_status(row)} | {row['verification']} | {state} |")
        lines += ["", "See qa/benchmark.json for review metrics and per-batch evidence.",
                  "The gate covers only this dataset. A diagnosis pass alone does not verify an application fix."]
    else:
        lines += ["## LLM exploration", "", f"{r['scenarios']} scenarios, {r['turns']} model turns, "
                  f"{r['filed']} findings. See qa/qa_report.md for evidence."]
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    path = "report.html" if r["mode"] == "offline-demo" else "summary.md"
    return title + "\n" + str(folder / path)
