# Crafter Web Interface

A browser interface for submitting research papers to Crafter, following execution, and retrieving results. The application uses vanilla HTML/CSS/JavaScript, a Node.js server, and SQLite. It runs one task at a time on a single host.

## Features

- Upload one PDF per task, up to 75 MB.
- Select an OpenAI-compatible remote API or an administrator-configured vLLM model.
- Follow queued, parsing, running, completed, and failed tasks with retained logs.
- Reopen shared history, view original PDFs, preview text, and download files or streamed ZIP archives.
- Create independent reruns, withdraw queued tasks, and delete finished tasks after confirmation.
- Enforce configurable runtime, storage, disk-space, and log limits.
- Keep submitted API keys in memory while tasks are queued or running; redact logs and check published outputs.

There are no accounts or task ownership boundaries. All visitors share task history and permitted deletion actions. Use a restricted course or laboratory environment.

## Setup

Requirements: macOS or Linux and conda. The web application requires Node.js 22.13 or later and has no third-party npm dependencies.

Run these commands from the repository root:

```sh
conda env create -f environment.yml
conda run -n crafter-web npm test
conda run -n crafter-web npm start
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000). Without an integration configuration, the interface and history are available, but task submission is rejected with a setup explanation.

## Configure Crafter

Prepare the existing Crafter/PTC repository, its dependencies, and the actual MinerU runtime and model assets in a separate conda environment. MinerU is the only paper preprocessor. There is no alternate parser fallback. Reproducible engine/MinerU installation and model-asset provisioning still require deployment validation.

1. Copy `config/ptc.example.json` to `config/server.json`.
2. Set `ptc.repo`, `ptc.condaEnv`, and `ptc.condaExecutable` for the deployment.
3. Set `parser: "mineru"` and provision the MinerU model assets and supported hardware/service configuration.
4. Run the integration check and start the application:

```sh
conda run -n crafter-web npm run check:ptc
conda run -n crafter-web npm start
```

The check verifies the configured repository's entry point and importable dependencies without calling a model. Passing it does not establish that MinerU assets, hardware, or the complete engine are operational. Supply a base URL, model name, and API key in the remote-mode form. Configure `localModels` on the server to enable an actual team-managed vLLM endpoint; none is included by default. Store service credentials in environment variables referenced by `apiKeyEnv`, never in configuration files.

For a host without a GPU, set `ptc.mineruDevice` to `cpu` and configure a shared Pipeline model directory. See [CPU-only preprocessing](docs/CRAFTER_INTEGRATION.md#cpu-only-preprocessing).

See [Crafter integration](docs/CRAFTER_INTEGRATION.md) for adapter behavior, generic command integration, and deployment checks.

## Optional shared task history

This branch includes three AlexNet runs in `examples/shared-history`, one completed and two failed. From the repository root, run `npm run history:open -- examples/shared-history` and open `http://127.0.0.1:3001` to see their logs and published files. The snapshot omits the original PDFs and abbreviates local home directories in the logs as `~`.

On the `feature/history-snapshots` branch, export from a running Crafter Web instance and share the resulting directory. Teammates on the same branch can open it in a separate read-only viewer with Node.js 22.13 or later. The usual `npm start` continues to load local history.

```sh
# On the machine with the task history
npm run history:export -- ./team.crafter-history

# On the recipient's machine, after copying or unpacking the directory
npm run history:open -- ./team.crafter-history
```

Open `http://127.0.0.1:3001` to browse the shared tasks, read their logs and download published files. The viewer uses an in-memory task index and works without MinerU or an API key.

Export includes completed and failed tasks. To share a subset, append their task IDs to the export command. Original PDFs are optional with `--include-pdfs`. Set `--url` on export to select a source other than `http://127.0.0.1:3000`, or `--port` on open to choose another viewer port. Each export writes a new directory. To share all its files together, zip the directory and send the archive to your intended recipients.

## Offline demonstration

```sh
conda run -n crafter-web npm run demo
```

Upload [examples/sample-paper.pdf](examples/sample-paper.pdf) and select the workflow demonstration model. This mode uses explicitly labeled test fixtures. It does not call a model, extract scientific content, or implement the paper. Demonstration data is kept separately under `var/demo`.

## Interface readability updates

These changes were merged from the `daiheng-dev` branch in [PR #1](https://github.com/FangruLinghu/crafter-web-interface/pull/1).

- **Text contrast:** 63 text colors in `public/styles.css` were darkened to meet the WCAG AA contrast ratio of 4.5:1. Each color keeps its original hue. Examples are task dates, metadata labels, inactive tabs, file sizes, help text, and status badges, which previously measured 2.0–3.2:1. `--muted` changed from `#7a8683` to `#5f6b68`. White text on dark buttons is unchanged.
- **Font sizes:** The smallest text is now 11px. Previously, text was as small as 7px. Text set at 7–10px is now 11px, and text set at 11px is now 12px.
- **Failed count:** The summary row has a fifth **Failed** card (`#stat-failed`) next to All, Queued, Running, and Completed. On screens 600px wide or narrower, **All tasks** spans the first row, and the remaining four cards form a 2×2 grid.
- **Demo banner:** The demo notice was two sentences with the same meaning. It is now one sentence. The text changed in `src/config.js` and in the fallback in `public/app.js`.
- **Delete button:** The ⌫ icon is now a labeled button. It reads **Delete**, or **Withdraw** for a queued task, and has a red outline. The tooltip still explains why the button is disabled during parsing or generation.

- **Progress stepper:** Task details now show a four-step bar: Queued → Parsing paper → Generating code → Completed. Completed steps show a check mark. The current step is highlighted and labeled *In progress*, or *Waiting* while queued. A failed task shows a red ✕ on the stage where it stopped, labeled *Stopped here*.
  - To support this, the task database has a new nullable `failedStage` column. It records `Queued`, `Parsing`, or `Running Crafter`. `TaskStore.update` sets it automatically when a task changes to `Failed`, so every failure path records it, including timeouts, storage limits, server interruptions, and withdrawals. Later updates do not overwrite it.
  - The database schema version is now 2. Version 1 databases gain the column automatically at startup. Tasks that failed before the upgrade have no recorded stage, so the stepper marks the last step *Failed* with the note *Stage not recorded*.
  - Code: `src/store.js` (column, migration, recording), `public/app.js` (`stepStates` and `renderSteps`), `public/index.html` (`#task-steps`), and `public/styles.css` (`.task-steps`). The pulse animation on the current step stops when the system's reduced-motion setting is on.

The interface update passed the 38 web tests available at that revision. This includes a new test for `failedStage` recording and the version 1 to version 2 upgrade. Desktop and 375px phone layouts were checked in the browser in demo mode, with no horizontal overflow or clipped controls. A demo configuration with a deliberately failing generation step was used to check the stepper at each stage: queued, running, failed during generation, and completed. That run also confirmed the Failed count and the Withdraw label on a queued task.

## Verification and deployment status

On macOS, MinerU 2.7.6 parsed a 12-page research PDF using the CPU Pipeline backend and shared weights. The external Crafter partitioner read 14 sections and three figures. Task publication checks the planned files against the downloadable codebase and records a complete published inventory. Text previews show a bounded sample of large files.

On this paper DeepSeek planned 46 files and reached the 60-minute limit configured for that run with 18 partial files. The web interface retained the original PDF, previews and byte-checked downloads. The [acceptance record](docs/TESTING.md) includes the run times, provider failures, browser measurements and Linux recovery results. The [requirements mapping](docs/REQUIREMENTS.md) uses the identifiers in Group 8's submitted proposal.

## TODO — deployment acceptance

- [ ] Reproduce the engine environment and model provisioning on a clean target Linux server.
- [ ] Exercise target-Linux forced interruption and process recovery, including queue continuation.
- [ ] Run the complete workflow on the team-managed vLLM endpoint when the service becomes available.
- [ ] Measure representative multi-visitor responsiveness and characterize provider failure modes and run-to-run variation for the final demonstration.

## Configuration and data

Selected defaults are configurable in `config/server.json`. Sizes use decimal bytes; durations use milliseconds.

| Setting | Default | Purpose |
| --- | ---: | --- |
| `maxUploadBytes` | 75,000,000 | Maximum PDF size; cannot exceed 75 MB |
| `taskTimeoutMs` | 10,800,000 | Three hours from the start of parsing, excluding queue time |
| `terminationGraceMs` | 5,000 | Grace period before forced termination |
| `maxTaskBytes` | 2,000,000,000 | Per-task retained and temporary files |
| `maxTotalBytes` | 10,000,000,000 | Application data directory |
| `minFreeBytes` | 1,000,000,000 | Minimum remaining disk space |
| `logMaxBytes` | 2,000,000 | Retained log size |
| `pollIntervalMs` | 2,000 | Browser update interval |
| `maxPreviewBytes` | 262,144 | Maximum text-preview size |

SQLite stores metadata; task directories retain the input PDF, log, private processing files, and checked outputs. ZIP archives are generated on demand without cached archives. Automatic cleanup does not delete retained papers or results to make space. Stop the server before backing up the database and task directories together.

Tasks do not resume automatically after restart. Unfinished tasks receive a failure explanation when safely recoverable. If surviving processes cannot be verified or stopped, execution and deletion remain blocked for administrator review. Remote reruns require the key to be entered again.

The server binds to loopback. For remote use, prefer an SSH tunnel or a restricted HTTPS reverse proxy. Set `publicOrigin` to the exact browser-facing HTTPS origin when using a proxy; see the integration guide. Do not expose the shared application as an unrestricted public service.

## Tests and documentation

```sh
conda run -n crafter-web npm test
# Use the engine environment configured as ptc.condaEnv:
conda run -n ptc python -B -m unittest discover -s test -p 'test_ptc*.py' -v
```

Replace `ptc` with the configured engine environment name. The adapter tests use `PTC_TEST_REPO` to locate the external repository when needed.

- [API reference](docs/API.md)
- [Crafter integration](docs/CRAFTER_INTEGRATION.md)
- [Requirements coverage](docs/REQUIREMENTS.md)
- [Testing and acceptance](docs/TESTING.md)
- [Changelog](CHANGELOG.md)
