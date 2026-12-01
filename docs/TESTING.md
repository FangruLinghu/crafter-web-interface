# Testing and acceptance

## Run the suites

From the repository root:

```sh
conda run -n crafter-web npm test
conda run -n crafter-web npm run check:ptc
# Replace ptc with the engine environment configured in config/server.json:
conda run -n ptc python -B -m unittest discover -s test -p 'test_ptc*.py' -v
```

The integration check and repository-dependent adapter tests require an installed external PTC checkout. Configure `PTC_TEST_REPO` for tests that need it. The web environment contains Node.js; engine tests run in the separately prepared Python environment. Offline fixtures do not make model calls or run actual MinerU models. Import/dependency checks do not verify model assets, supported hardware, services, or complete engine execution.

## Application coverage

| Area | Checks |
| --- | --- |
| Uploads and configuration | Single PDF, 75 MB boundary, corrupt inputs, model settings, restricted request origins, and unavailable integration |
| Persistence | SQLite metadata, original PDF retention, shared history, normal shutdown/restart, and independent reruns |
| Scheduling | FIFO execution, one active task, deletion/start races, expected outputs, partial results, and queue progress after termination |
| Process control | Literal arguments, credential-environment isolation, TERM/KILL handling, descendants, and recovery identifiers |
| Storage and files | Task/total/disk thresholds, waiting explanations, traversal and link rejection, safe descriptor reads, output redaction, and crash-temporary-file cleanup |
| Logs | Keys split across chunks, UTF-8, bounded retention, truncation notices, and output without line breaks |
| Downloads | Streamed ZIP integrity, backpressure, disconnects, source-stream cleanup, and deletion cleanup failures |
| Startup | Concurrent stale-lock reclamation and single ownership of the data directory |

Tests use actual HTTP, SQLite, filesystem operations, and controlled subprocesses. Offline execution scripts are labeled demonstration fixtures. ZIP checks also use the platform's `unzip -t` when available. These checks verify the web application and its controlled adapters; they do not certify arbitrary generated code or external model services.

## Adapter coverage

Adapter regression tests cover configuration, working-directory expansion, MinerU-only selection and controlled parser-output checks, planned files and success markers, unsafe paths and links, child credential removal, awaited background writes, safe file snapshots, provider tool-message conversion, token parameters, and thinking-text handling. Controlled or substituted parser results do not demonstrate real MinerU execution.

## Acceptance record, 2026-11-29

The checks below use the functional requirements and user workflows in the [submitted proposal](https://docs.google.com/document/d/1HD3rFYqdlhxlTbIChZddIGCJdffjETH6/edit) and the open milestones in the [Group 8 midterm report](https://docs.google.com/document/d/1hMV8uNEmPcbuQbeXJp62ltjxjbmBeJkI/edit).

| Check | Observation |
| --- | --- |
| Regression | 42 web tests passed on macOS with Node 22.17.0 and again in a Linux Node 22 Alpine container with loopback HTTP enabled. All 18 Python adapter tests passed in the engine environment. The tests include schema migration, failure-stage recording, provider error reporting, missing image references, credential redaction, publication of generated modules and bounded large-file previews. |
| Linux restart | In a network-isolated container the Node server was killed while its task had a live descendant ignoring SIGTERM. On restart the scheduler terminated the descendant, recorded the failure stage, marked the interrupted queued task failed, and completed a fresh submission. |
| Real parser | The 378,763-byte research PDF [A Fast, Minimal Memory, Consistent Hash Algorithm](https://arxiv.org/abs/1406.2294) was submitted as multipart data. MinerU returned 12 pages of normalized content. The original PTC partitioner recorded 14 sections and three figures, all with local image files. |
| Cold remote generation | A fresh upload (task `ceac40ee-4242-407f-b788-53f046b9b908`) ran via `https://api.deepseek.com`, model `deepseek-flash`. Observed Queued, Parsing, Running Crafter, then Failed with reason `timeout` at the configured 60 minutes (19:11:36–20:11:37 UTC). Crafter planned 46 files and retained 18 partial files. The ledger recorded 83 responses, 3,475,388 input tokens and 915,010 output tokens. A cold successful generation was not demonstrated by this run. |
| Retained remote result | After restart all 18 individual HTTP downloads matched their ZIP entries byte-for-byte, the original PDF matched the upload, and the text preview was available. Chrome reopened the history entry, showed the timeout and partial-results label, previewed real output, downloaded both the ZIP and original PDF, and displayed an empty key field in the rerun form. The ZIP passed `unzip -t`. A scan of 136 retained files found zero occurrences of the task key. |
| Remote failure | MiniMax returned HTTP 402 for an account with insufficient balance. A separate request using a deliberately invalid key returned HTTP 401. After the fixes the HTTP task detail contained the authentication explanation, the failed stage was `Running Crafter`, the log remained readable. A byte scan of all 55 retained files for the 402 run and all 34 for the 401 run found zero occurrences of the respective submitted credential. |
| Publication of previously generated code | Independently replayed publication on the external engine’s existing FTRL output. All 76 planned files were available; the 93 published files matched the manifest and ZIP entry-by-entry and byte-for-byte. A different archived run missing its dependency file was correctly rejected. This check used existing output and made no model calls. |
| Browser | Headless Chrome exercised empty submission followed by drag-and-drop, task completion, text preview, ZIP and original-PDF download, rerun, and confirmed deletion. The independent demo rerun survived deleting the source task. Completion and the final log appeared within 1.85 s of the stored finish time. |
| Real-task browser latency | During a live remote generation, a separate browser observed three new log entries 0.62, 1.72 and 0.74 s after the HTTP logs endpoint first exposed them (120 ms sampling). These measurements cover one local browser. |

Environment for real preprocessing and generation: macOS 14.6 arm64, Python 3.10.20, MinerU 2.7.6, PyTorch 2.10.0, OpenAI SDK 2.29.0, external PTC revision `01f3a06`. Shared local `opendatalab/PDF-Extract-Kit-1.0` Pipeline weights used revision `ad64d73c843a04dc6dbfcbca9ba878b4fae795ee`. The PDF SHA-256 was `a584c60d2b07943b3228bda99457fa95178317b631b2f9cce8463340bcdbef16`. The CPU option was enabled, figure analysis was off, and debugging was enabled.

## Deployment acceptance

In a targeted AlexNet check, the original MiniMax gap-analysis prompt reached the 16,384-token output limit on all 11 responses. Replaying the same parsed input and prompt with `MiniMax-M3.1-Flash` and `reasoning_effort="low"` produced valid JSON in one request (62.5 s, 5,378 output tokens including 868 reasoning tokens). The response contained 26 references and 12 gaps. This check covered the initial gap-identification call. The restarted web server reported a three-hour task limit.

The team-managed vLLM run is deferred until an endpoint is available. Clean provisioning on the target Linux host, multi-visitor latency, actual provider rate-limiting behavior, and scientific accuracy require separate measurements. The token ledger records usage; monetary totals depend on provider billing. See [deployment acceptance](../README.md#todo--deployment-acceptance).
