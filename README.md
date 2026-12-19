# Trace QA Agent

Find suspicious agent runs, choose a small set for investigation, then test whether a diagnosis agent can explain those runs with evidence. Save failed checks and retest them on the next version.

## Start here

Extract the ZIP. Open a terminal in the folder that contains this README. Python 3.10 or newer is the only dependency for the offline workflow. The sample HTML report in `examples/demo-report.html` also opens on its own.

```sh
python -m trace_qa demo
```

On Windows, `py -3 -m trace_qa demo` also works when the Python launcher is installed. The demo uses synthetic traces and two versions of a local diagnosis adapter. It needs no API key, packages or network connection.

Open **reports/demo/report.html**. Expand any case to see the request, the reply, and the evidence from the second run. For a technical review, open `reports/demo/result.json` and `reports/demo/candidate/batch-001/qa_report.json`.

### What the default run demonstrates

| Step | Result with seed 7 |
| --- | --- |
| Generate agent activity | 20,000 synthetic traces |
| Group similar execution paths and errors | 8 clusters |
| Inspect a stratified sample and audit apparently healthy traces | 1,484 sample draws, 1,474 distinct traces checked locally |
| Select examples and controls | 12 distinct cases, including a recovered retry |
| Test the baseline diagnosis | 10 of 12 passed. Two diagnoses omitted root-cause evidence. |
| Replay the same cases on a corrected example adapter | 12 of 12 passed, including both exact regression checks |

In the first mismatch the user requested order **7631**. The tool looked up **7657**, and the reply referred to that other order. Every tool call completed successfully. The baseline diagnosed an order mismatch but left the root-cause span list empty. Rule P3 caught the missing citation. The candidate included the specific lookup span. The harness compares the two diagnoses on the same input. It never changes the ordering application.

The two failed cases illustrate one deliberately planted defect in the local adapter. The results show how the QA loop behaves on this fixture. They do not measure a deployed system, production savings or an LLM's accuracy.

## Choose a workflow

| Command | What it does | Network and cost |
| --- | --- | --- |
| `demo` | Synthetic discovery, baseline checks, exact replay, HTML walkthrough | Offline |
| `scan` | Split a raw OTLP JSON export into traces and build a review queue | Offline |
| `check` | Prioritize reviewed evidence, run P1–P5, save evidence and retest matching bugs | Local with `--target example`. Other targets depend on configuration. |
| `explore` | Give prioritized cases to the original four-tool LLM planner | Sends data to a model and may incur costs |

All commands support `--help`. Programs write to `reports/<command>/` unless you specify `--output`. Use distinct directories to retain separate run reports. The default history file for the combined CLI is `.qa/trace-qa-regressions.json`.

### Try your existing cases

```sh
python -m trace_qa check --dataset examples/reviewed-traces.json --target example
```

The included three synthetic samples cover a tool failure, neutral monitors and a recovered retry. The example target is limited to the synthetic demonstration domains. The before/after demo also produces a reusable `reports/demo/selected.json` dataset.

### Start from raw traces

```sh
python -m trace_qa scan --otel examples/order-export.json --source synthetic --limit 6
```

1. Review the selection reasons in `reports/scan/triage.json`. The program makes no diagnosis calls in this step.
2. Copy `reports/scan/review-queue.json` to a private working file. Set the source if missing, add a reviewer and review reference, and enter the independent expected assessment, detections, decisive evidence IDs and allowed actions. Use the format in `examples/reviewed-traces.json`. Scan does not prefill expected answers from its own predictions.
3. Run `check` on the completed dataset. Unreviewed cases cannot produce a passing diagnosis check.

The importer supports the OTLP JSON subset documented in [the integration notes](docs/integration.md). It keeps the selected trace's original span IDs. Session-level cases spanning several traces require a reviewed packet with explicit ordered turn references.

### Connect a real diagnosis agent

Supply a trusted command that reads one telemetry packet on stdin and emits one completed diagnosis on stdout. Use [the adapter contract](docs/adapter-contract.md) and [our local example adapter](trace_qa/example_target.py). The example below assumes you have created a real `team_adapter.py`. A NeatLogs endpoint or deployment credential was not provided.

```sh
python -m trace_qa check --dataset reviewed.json --target command --target-id staging-diagnosis --adapter-command '["python","team_adapter.py"]' --limit 12
```

Keep the same target ID and history path across revisions of the same target. On repeated cases the benchmark checks exact packet, expectation, review identity, target and rule contract before resolving stored bugs. A different case cannot resolve a previously recorded failure. Different deployments should have distinct IDs. An optional `--verifier-command` accepts a JSON argument array for a trusted test runner. A passing diagnosis alone gives no assurance that a software fix works.

### Optional agentic exploration

```sh
python -m trace_qa explore --dataset reports/demo/selected.json --target example --limit 4 --turns 20
```

This uses an OpenAI planner and the local example diagnosis target. Set `OPENAI_API_KEY` in the environment only if you intend to make model calls. The planner can run a scenario, read the trace, check rules and file evidenced findings. It may choose variants or stop early. Use `check` to exercise every submitted case within the specified budget. The `reference` target also uses an OpenAI model and is separate from a deployed NeatLogs runner. No automatic fallback switches targets.

## Release checks and privacy

- `check` returns **0** for a complete pass on the supplied dataset, **1** for confirmed findings and **2** for incomplete execution, missing configuration, unverifiable work or omitted cases. A budget below the dataset size keeps the gate incomplete. Increase `--limit` explicitly if all cases need testing. Each diagnosis may trigger additional work inside an external runner.
- `demo` succeeds only if the expected baseline evidence failure is reproduced and fixed on replay. `scan` success indicates a queue was generated. `explore` reports exploratory coverage. Only the reviewed check is designed as a dataset gate.
- Treat raw telemetry, reviewed datasets, reports, prompts and regression history as sensitive. Work with authorized, sanitized data. The importer preserves original evidence. There is no automatic guarantee of redaction. A live target receives case packets. An LLM planner can also see expectations and prior history. Avoid real customer data in public repositories, CI logs, caches and shared artifacts.
- GitHub Actions runs offline tests and the demo on changes. A manual configured diagnosis job uses the reviewed gate. Nightly runs, report uploads and cache retention are opt-in. See [configuration](docs/integration.md#ci-configuration).
- One writer per history file. The CLI runs in memory and processes diagnosis requests sequentially. Capacity at a million real traces has not been established.

## Test and inspect

```sh
python -m unittest -q
python -m trace_qa --help
```

See [integration and design](docs/integration.md) for module boundaries and limitations. The original [QA harness](docs/qa-agent.md) and [statistical triage experiment](docs/triage/README.md) remain available as separate entry points. The standalone triage experiment uses a simulated judge. Its hypothetical cost figures and model labels are not used to grade this combined workflow.
