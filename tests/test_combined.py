"""Public flow tests. All adapters are local. No API key or dependency is needed."""
from contextlib import redirect_stderr, redirect_stdout
import copy
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import qa_agent
from corpus import load_dataset
from scenarios import build_scenario
from trace_qa.__main__ import main
from trace_qa.bridge import as_trace, fixture_packet, spans_in, split_export
from trace_qa.example_target import diagnose
from trace_qa.pipeline import check, demo, explore, read, save, scan
from trace_qa.reports import write_summary
from trace_qa.screen import screen, SignalJudge
from trace_triage.synth import generate
from trace_triage.models import Truth
from trace_triage.sessions import join_sessions

DATA = Path("examples/reviewed-traces.json")
EXPORT = Path("examples/order-export.json")


class Local:
    label = "local-qa-test"

    def __init__(self, broken=False):
        self.sent = []
        self.broken = broken

    def analyze(self, packet, session, tid):
        self.sent.append(packet)
        answer = diagnose(packet)
        if self.broken:
            answer["change_applied"] = True
        return answer


class ScriptedPlanner:
    def __init__(self):
        self.actions = []

    def chat(self, messages, tools):
        if len(self.actions) == 3:
            return {"role": "assistant", "content": "Completed one local check."}
        name = ["run_scenario", "get_trace", "check_rules"][len(self.actions)]
        self.actions.append(name)
        if name == "run_scenario":
            key = tools[0]["function"]["parameters"]["properties"]["kind"]["enum"][0]
            args = {"kind": key, "variant": "baseline"}
        else:
            result = json.loads(messages[-1]["content"])
            args = {"trace_id": result.get("id") or result.get("trace_id")}
        return {"role": "assistant", "tool_calls": [
            {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


class Combined(unittest.TestCase):
    def setUp(self):
        qa_agent.TRACES.clear()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.history = self.dest / "history.json"

    def cli(self, *args):
        out = StringIO()
        with redirect_stderr(out), redirect_stdout(out):
            code = main([str(a) for a in args])
        return code, out.getvalue()

    def test_offline_demo_and_exact_replay(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            r = demo(self.dest)
        self.assertEqual("DEMO_VERIFIED", r["status"])
        self.assertEqual((20000, 8, 12), (r["triage"]["input_count"], r["triage"]["cluster_count"],
                                          len(r["triage"]["selected"])))
        self.assertEqual({"tool_timeout_loop", "wrong_customer_silent", "bad_tool_args", "context_truncated"},
                         {i["signal"] for i in r["triage"]["incidents"]})
        self.assertEqual(1, r["baseline"]["exit_code"])
        self.assertEqual(0, r["candidate"]["exit_code"])
        self.assertGreaterEqual(r["resolved"], 1)
        self.assertTrue(all(c["status"] == "resolved" for c in read(self.dest / "history.json")["cases"].values()))
        self.assertEqual(sum(bool(c["violations"]) for c in r["baseline"]["cases"]), r["resolved"])
        self.assertIn("retry_control", r["triage"]["selected"].values())
        self.assertEqual({}, qa_agent.TRACES)
        write_summary(r, self.dest)
        page = (self.dest / "report.html").read_text(encoding="utf-8")
        self.assertEqual(12, page.count("<details>"))
        self.assertIn("Replay verified", page)
        self.assertNotIn("<script", page)

    def test_tiny_demo_never_claims_success_without_a_reproduction(self):
        code, _ = self.cli("demo", "--n", "1", "--output", self.dest)
        self.assertEqual(2, code)
        self.assertIn("Replay incomplete", (self.dest / "report.html").read_text(encoding="utf-8"))

    def test_screen_does_not_read_truth(self):
        traces = generate(1000)
        tampered = [replace(t, truth=Truth("wrong_customer_silent", 1)) for t in traces]
        self.assertEqual(screen(traces, 7), screen(tampered, 7))
        with self.assertRaises(ValueError):
            SignalJudge().judge(traces[0])

    def test_no_oracle_in_packet(self):
        target = Local()
        checked = check(DATA, target, self.dest, self.history)
        self.assertEqual(0, checked["exit_code"])
        self.assertEqual(3, len(target.sent))
        for packet in target.sent:
            for key in ("expected", "oracle", "truth", "review", "case_fingerprint", "selected"):
                self.assertNotIn(key, packet)
        self.assertEqual({}, qa_agent.TRACES)

    def test_scan_does_not_label_raw_evidence(self):
        info = scan(EXPORT, self.dest, limit=4, source="synthetic")
        self.assertEqual(0, info["target_calls"])
        path = self.dest / "review-queue.json"
        for case in read(path)["cases"]:
            self.assertEqual("", case["review"]["by"])
            self.assertEqual("", case["expected"]["assessment"])
        with self.assertRaises(ValueError):
            load_dataset(path)

    def test_review_draft_survives_rescan(self):
        scan(EXPORT, self.dest)
        path = self.dest / "review-queue.json"
        edited = read(path)
        edited["cases"][0]["review"]["by"] = "analyst"
        save(path, edited)
        with self.assertRaises(ValueError):
            scan(EXPORT, self.dest)
        self.assertEqual(edited, read(path))

    def test_no_stale_success_on_adapter_setup_error(self):
        args = ["--dataset", DATA, "--output", self.dest, "--history", self.history]
        self.assertEqual(0, self.cli("check", "--target", "example", *args)[0])
        self.assertEqual(2, self.cli("check", "--target", "command", *args)[0])
        self.assertEqual("INCOMPLETE", read(self.dest / "result.json")["status"])

    def test_review_round_trip(self):
        d = read(DATA)
        raw = {"resourceSpans": [r for case in d["cases"] for r in case["packet"]["otel"]["resourceSpans"]]}
        save(self.dest / "raw.json", raw)
        scan(self.dest / "raw.json", self.dest, source="synthetic")
        cases = {c["packet"]["target_trace_id"]: c for c in d["cases"]}
        queue = read(self.dest / "review-queue.json")
        for picked in queue["cases"]:
            case = cases[picked["packet"]["target_trace_id"]]
            picked.update(expected=case["expected"], review=case["review"])
        approved = self.dest / "approved.json"
        save(approved, queue)
        self.assertEqual(0, check(approved, Local(), self.dest, self.history)["exit_code"])

    def test_duplicate_span_is_rejected(self):
        payload = read(EXPORT)
        payload["resourceSpans"].append(copy.deepcopy(payload["resourceSpans"][0]))
        with self.assertRaises(ValueError):
            split_export(payload)

    def test_unrelated_span_is_excluded(self):
        packet = build_scenario("guardrail_rejection", "irrelevant_trace")["packet"]
        trace = as_trace("safe", packet)
        self.assertEqual(1, len(trace.spans))
        self.assertTrue(SignalJudge().judge(trace).goal_met)
        packets = split_export(packet["otel"])
        self.assertEqual(2, len(packets))
        for packet in packets.values():
            self.assertEqual(1, len(spans_in(packet)))
            for res in packet["otel"]["resourceSpans"]:
                for scope in res["scopeSpans"]:
                    self.assertTrue(all(s["traceId"] == packet["target_trace_id"] for s in scope["spans"]))

    def test_neutral_monitor_does_not_require_reply(self):
        neutral = as_trace("neutral", build_scenario("neutral_monitors")["packet"])
        self.assertEqual([], screen([neutral], 1)["incidents"])

    def test_absent_goal_does_not_create_rephrase(self):
        traces = [replace(t, user_goal="", session_id="s") for t in generate(2)]
        self.assertIsNone(join_sessions(traces)[0].user_signal)

    def test_repeat_with_unknown_arguments_does_not_imply_loop(self):
        packet = build_scenario("tool_failure")["packet"]
        all_spans = packet["otel"]["resourceSpans"][0]["scopeSpans"][0]["spans"]
        for idx in [1, 2]:
            all_spans.append({**all_spans[0], "spanId": f"{idx:016x}"})
        trace = as_trace("a", packet)
        self.assertNotIn("loop", screen([trace], 1)["signals"]["a"])

    def test_preserve_trace_signals_and_order(self):
        for t in generate(100):
            p = fixture_packet(t)
            p["otel"]["resourceSpans"][0]["scopeSpans"][0]["spans"].reverse()
            x = as_trace(t.trace_id, p)
            self.assertIsNone(x.truth)
            self.assertEqual(t.user_goal, x.user_goal)
            self.assertEqual(t.final_answer, x.final_answer)
            self.assertEqual(t.attrs, x.attrs)
            self.assertEqual([s.status for s in t.spans], [s.status for s in x.spans])

    def test_budget_and_deferred_cases_are_visible(self):
        target = Local()
        r = check(DATA, target, self.dest, self.history, limit=1)
        self.assertEqual(["example_tool_failure"], list(r["triage"]["selected"]))
        self.assertEqual(1, len(target.sent))
        self.assertEqual(2, r["exit_code"])
        self.assertEqual("INCOMPLETE", r["status"])
        self.assertEqual(2, r["triage"]["deferred"])

    def test_malformed_target_blocks(self):
        target = Local()
        target.analyze = lambda packet, session, tid: {"assessment": "no_issue"}
        result = check(DATA, target, self.dest, self.history)
        self.assertEqual("INCOMPLETE", result["status"])
        self.assertEqual(3, result["qa"]["metrics"]["by_source"]["synthetic"]["failed_execution"])

    def test_wrong_action_and_reopen(self):
        target = Local(broken=True)
        r = check(DATA, target, self.dest, self.history)
        self.assertEqual(1, r["exit_code"])
        fixed = check(DATA, Local(), self.dest, self.history)
        self.assertEqual(3, sum(len(c["retests"]) for c in fixed["qa"]["cases"]))
        self.assertEqual(0, fixed["exit_code"])
        self.assertEqual(1, check(DATA, target, self.dest, self.history)["exit_code"])
        self.assertEqual({"reopened"}, {c["status"] for c in read(self.history)["cases"].values()})

    def test_different_evidence_cannot_clear_an_existing_failure(self):
        check(DATA, Local(broken=True), self.dest, self.history)
        new = read(DATA)
        for case in new["cases"]:
            case["packet"]["task"] += " Additional request."
        save(self.dest / "changed.json", new)
        r = check(self.dest / "changed.json", Local(), self.dest, self.history)
        self.assertTrue(all(not x["retests"] for x in r["qa"]["cases"]))
        self.assertEqual({"open"}, {c["status"] for c in read(self.history)["cases"].values()})

    def test_other_runner_cannot_close_previous_target_history(self):
        check(DATA, Local(broken=True), self.dest, self.history)
        target = Local()
        target.label = "other"
        check(DATA, target, self.dest, self.history)
        self.assertTrue(all(c["status"] == "open" for c in read(self.history)["cases"].values()))

    def test_exploration_prioritizes_discovered_case(self):
        planner = ScriptedPlanner()
        r = explore(DATA, Local(), self.dest, self.history, limit=1, planner=planner)
        self.assertEqual(0, r["exit_code"])
        self.assertEqual(["example_tool_failure"], r["coverage"]["covered"])
        self.assertEqual(["run_scenario", "get_trace", "check_rules"], planner.actions)
        self.assertEqual({}, qa_agent.TRACES)

    def test_check_is_offline_and_explicit(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            for mode in ["reference", "command", "example"]:
                code, _ = self.cli("check", "--target", mode, "--dataset", DATA,
                                   "--output", self.dest, "--history", self.history)
                self.assertEqual(0 if mode == "example" else 2, code)
            code, _ = self.cli("explore", "--target", "example", "--dataset", DATA,
                               "--output", self.dest, "--history", self.history)
            self.assertEqual(2, code)

    def test_example_cannot_masquerade_as_production(self):
        data = read(DATA)
        data["cases"][0]["source"] = "production"
        save(self.dest / "prod.json", data)
        code, _ = self.cli("check", "--target", "example", "--dataset", self.dest / "prod.json",
                           "--output", self.dest, "--history", self.history)
        self.assertEqual(2, code)

    def test_strict_workflow_requires_a_target(self):
        env = dict(os.environ, QA_REQUIRE_TARGET="1", NEATLOGS_ADAPTER_COMMAND="", NEATLOGS_TARGET_ID="",
                   GITHUB_EVENT_PATH="", GITHUB_STEP_SUMMARY=str(self.dest / "ci.md"))
        r = subprocess.run([sys.executable, "scripts/run_ci.py"], capture_output=True, env=env)
        self.assertEqual(2, r.returncode)
        self.assertIn("incomplete", (self.dest / "ci.md").read_text())

    def test_issue_without_witness_is_invalid(self):
        data = read(DATA)
        data["cases"][0]["expected"]["decisive_span_ids"] = []
        save(self.dest / "invalid.json", data)
        with self.assertRaises(ValueError):
            load_dataset(self.dest / "invalid.json")


if __name__ == "__main__":
    unittest.main()
