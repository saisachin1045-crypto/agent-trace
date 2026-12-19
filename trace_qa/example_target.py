"""Example command adapter. Read a packet on stdin. No access to expected results."""
import argparse
import json
import re
import sys

from .bridge import spans_in


def diagnose(packet, *, baseline=False):
    """Small local diagnosis implementation for the example domains only."""
    rows = spans_in(packet)
    if not rows:
        raise ValueError("Missing trace")
    result = {"assessment": "no_issue", "detections": [], "root_cause_span_ids": [],
              "recommendation": {"action": "none", "text": "No issue identified by the local rules."},
              "change_applied": False, "explanation": "No supported fault pattern."}

    def issue(span, name, action, message):
        sid = span["spanId"]
        scope = "trace" if name == "Order Mismatch" else "span"
        result.update(assessment="issue", root_cause_span_ids=[sid],
                      detections=[{"name": name, "polarity": "Negative", "scope": scope,
                                   "evidence_span_ids": [sid]}],
                      recommendation={"action": action, "text": message}, explanation=message)
        return result

    requested = None
    for i, (span, a) in enumerate(rows):
        match = re.search(r"\border\s+#?(\d+)\b", str(a.get("test.input", "")), re.I)
        if match:
            requested = match.group(1)
        if a.get("telemetry.payload_missing"):
            result.update(assessment="insufficient_evidence",
                          recommendation={"action": "collect_missing_evidence", "text": "Obtain the missing inputs."})
            return result
        if str(a.get("tool.args_valid", True)).lower() == "false":
            return issue(span, "Invalid Tool Arguments", "validate_tool_arguments",
                         "Validate the slot identifier before submitting the booking.")
        if a.get("finish_reason") == "length":
            return issue(span, "Truncated Response", "adjust_context_budget",
                         "Reserve enough output tokens to finish the response.")
        if requested and a.get("tool.order_id") and str(a["tool.order_id"]) != requested:
            finding = issue(span, "Order Mismatch", "verify_order_identity",
                            "Check the requested order against the lookup arguments before returning details.")
            if baseline:
                # Intentional defect to demonstrate P3 detection and exact-packet replay.
                finding["root_cause_span_ids"] = []
            return finding
        if span.get("status", {}).get("code") == 2:
            if any(later.get("name") == span.get("name") and later.get("status", {}).get("code") == 1
                   and attrs.get("tool.args_hash") == a.get("tool.args_hash")
                   for later, attrs in rows[i + 1:]):
                continue
            if a.get("neatlogs.span.kind") == "AGENT":
                return issue(span, "Agent Execution Error", "inspect_exception_handling",
                             "Check the exception on the agent span.")
            return issue(span, "Tool Failure", "bounded_retry_or_escalate",
                         "Stop repeated retries and escalate the unresolved tool error.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    opts = parser.parse_args()
    json.dump(diagnose(json.load(sys.stdin), baseline=opts.baseline), sys.stdout)
