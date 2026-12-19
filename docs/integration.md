# How the two projects work together

## Trace to regression

1. `trace_qa/bridge.py` maps selected OTLP spans to `trace_triage.models.Trace`. For demo traffic it can also reconstruct an evidence packet with deterministic IDs. Unrelated traces stay outside the selected evidence.
2. `trace_qa/screen.py` removes synthetic truth before calling `trace_triage.pipeline.run`. Session joins, metadata checks, shape and error clusters, stratified sampling, a random clean-pool audit, change points and trace comparisons all run locally. A cached rule-based judge looks for tool errors, repeated timeouts, invalid arguments, truncated output, missing captured replies and differing numeric order identifiers. The original simulator is confined to the separate experiment.
3. The selector prioritizes one representative of each top incident, then an unflagged audit hit if available, comparable cases, clean controls, recovered retries and other examples as the budget permits. It deduplicates by case ID. An estimate applies to the cluster and depends on these rules. A slice associated with a prompt or release is a clue. Replay and external evidence are needed to establish causation.
4. `trace_qa/pipeline.py` keeps expectations out of selection. Only after selection does the demo use generator labels to supply the expected result. The raw export path requires independent human review. A reviewed dataset sends only the packet to the diagnosis command. The QA planner, if explicitly selected, can inspect expectations.
5. `benchmark.py` uses the original `QASession` tools, with batches of up to 12 cases. The original rule engine checks the diagnosis. It stores accepted bugs and retests exact history matches. The optional verifier must run its own isolated tests with baseline evidence. An invalid response, timeout or missing proof cannot verify a fix.
6. `trace_qa/reports.py` produces a Markdown summary and a self-contained synthetic HTML report. Each reviewed batch has its own detailed QA reports. `result.json` is the combined result for that run. The CLI exit code is authoritative for automation.

| Rule | Question |
| --- | --- |
| P1 | Do all cited IDs belong to the selected trace or reviewed session? |
| P2 | Are the detection, polarity and scope consistent with the reviewed labels? |
| P3 | Did the diagnosis cite the decisive spans? |
| P4 | Is the remedy category appropriate, and did a configured verifier report a failure? |
| P5 | Is the assessment correct, and did the diagnosis avoid claiming that it applied a fix? |

The runner checks structured fields. A person should review free-text explanations. The example domain adds **Invalid Tool Arguments**, **Truncated Response** and **Order Mismatch** to the existing catalog. The original tool failure label covers timeout loops.

## Import contract

`scan` accepts a single JSON object with `resourceSpans[].scopeSpans[].spans[]`. Use lower-case hexadecimal trace IDs (32 digits) and span IDs (16 digits). Duplicate or all-zero IDs in a trace are rejected. Each raw packet preserves the relevant resources and scopes. Protobuf, arbitrary application log lines and streaming collectors require a conversion step.

| Data | Recognized fields |
|---|---|
| Time and status | `startTimeUnixNano`, `endTimeUnixNano`, `status.code`, `status.message`, `error.type` |
| Span category | `neatlogs.span.kind`, `openinference.span.kind`, `gen_ai.operation.name`, `gen_ai.tool.name` |
| Input and response | `test.input`, `input.value`, `test.output`, `output.value`, `trace.final_answer` |
| Model | `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`, `finish_reason` |
| Tool | `tool.args_hash` for identical retries, `tool.args_valid` for validation, `tool.order_id` for example diagnosis |
| Attribution | `service.version`, `gen_ai.request.model`, `prompt.version`, `customer.tier`, `user.locale`, `input.length_bucket` |
| Session | `session.id`, `user.signal` |

Resource and span attributes accept scalar OTLP JSON values. Each trace is ordered by start time. Parallel work and partial instrumentation can make an apparent sequence ambiguous. The importer does not infer missing responses for workflow-only telemetry. A weak signal can be a false alarm and silent semantic failures outside the implemented patterns can be missed. A clean audit samples unflagged traffic. The selection is risk based, so measured QA rates refer only to evaluated cases. Demo costs are not modeled or billed.

## CI configuration

The packaged workflow runs tests and an offline demonstration. A deployment check requires the following repository variables and trusted files available to the runner.

- `QA_DATASET` is a path to the independently reviewed JSON file. Use an appropriate private provisioning step for sensitive data.
- `NEATLOGS_ADAPTER_COMMAND` is a JSON argument array. `NEATLOGS_TARGET_ID` identifies the deployment.
- `QA_LIMIT` defaults to 12. A smaller limit than the dataset size blocks completion.
- `QA_VERIFIER_COMMAND` can point to the team's isolated verification runner.
- `QA_NIGHTLY=true` enables scheduled checks. `QA_UPLOAD_REPORTS=true` and `QA_PERSIST_HISTORY=true` separately opt into uploads and cached history. Consider who can access the evidence before enabling either.
- Set `NEATLOGS_API_KEY` as a secret only when the adapter needs it. The command-target reviewed gate does not require an OpenAI planner key. Selecting the reference target needs `OPENAI_API_KEY` and may incur charges.

The workflow sets `QA_REQUIRE_TARGET=1`. Missing settings block the deployment check. The legacy launcher can still skip when run outside this workflow without the flag. Use the combined CLI for local assurance. The bundled workflow was tested through its Python launcher locally. GitHub-hosted execution and real provider calls require the appropriate environment.

## Source notes

- The baseline QA harness was imported from [saisachin1045-crypto/qa-agent](https://github.com/saisachin1045-crypto/qa-agent/tree/37e67ad596dd824da9e9d533df86ecef13c96956) at commit `37e67ad596dd824da9e9d533df86ecef13c96956`.
- The trace grouping and sampling code comes from the supplied `agent-trace-triage.zip`. The initial source archive SHA-256 is `44f1059199f3382f32cbc7657e273146292173996973e735b686a65762021fa0`. Git metadata and Python caches were excluded.
- This combined distribution adds the bridge, bounded selection, demo adapters, reviewed gate, automatic exact retests, reporting and integration tests. It also extends the QA catalog and validation and avoids joining blank user goals. Original design notes are kept as background. For this package, use the root README and this guide for commands and CI behavior.
