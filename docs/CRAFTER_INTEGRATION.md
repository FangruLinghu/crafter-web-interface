# Crafter integration

## PTC profile

The PTC adapter invokes the external repository's existing `src.main:main` entry point without modifying that checkout. Keep the engine repository and its Python dependencies in a separate conda environment.

Prepare the engine dependencies and the actual MinerU runtime and model assets in that environment. MinerU is the only supported paper preprocessor; no alternate parser is used. A verified, reproducible dependency and model-asset installation procedure remains deployment work.

Copy `config/ptc.example.json` to `config/server.json`, then configure:

| Field | Meaning |
| --- | --- |
| `ptc.repo` | Path to the external Crafter/PTC repository |
| `ptc.condaEnv` | Conda environment containing its dependencies |
| `ptc.condaExecutable` | Conda executable name or deployment-specific path |
| `ptc.parser` | `mineru`; the required paper-preprocessing implementation |
| `ptc.mineruDevice` | `auto` uses the default Hybrid backend. `cpu` selects the CPU-only Pipeline backend. |
| `ptc.mineruModelDir` | Optional path to an existing Pipeline model directory containing `models/`, shared across CPU tasks. Relative paths are resolved from the web repository. |
| `ptc.skipDebug` | Whether to skip the original debug stage; defaults to false |

Run from the web repository root:

```sh
conda run -n crafter-web npm run check:ptc
conda run -n crafter-web npm start
```

The check imports the configured engine entry point and checks its interface and importable dependencies. It makes no model requests and does not run MinerU with model assets. Startup rejects unavailable integration, but successful import checks alone do not prove that parser hardware, services, model files, or complete execution are ready.

In the interface, select Remote API and enter an HTTPS base URL, model name, and API key. Keys are not prefilled from server credentials, and remote reruns require re-entry. Configure `localModels` to enable a real vLLM endpoint; the default list is empty. Use `apiKeyEnv` to reference server-managed credentials for a local service.

### CPU-only preprocessing

Set `ptc.mineruDevice` to `cpu` and point `ptc.mineruModelDir` at the root of a provisioned Pipeline model directory. For MinerU 2.7.6, a complete `opendatalab/PDF-Extract-Kit-1.0` snapshot is one such directory. The adapter uses those files as a shared local model source and keeps parser output in the task directory. This avoids downloading model weights into each task's storage quota. Restart the web server after editing the configuration.

The adapter accepts native v2 content and converts MinerU 2.7's Pipeline output to the page-grouped format used by Crafter. The CPU setting applies to PDF preprocessing. Code generation still uses the remote API or the lab-managed model selected for the task.

The macOS acceptance environment used Python 3.10, `mineru[pipeline]==2.7.6`, PyTorch 2.10.0 and the external engine's Python dependencies. After installing the engine requirements and the Pipeline extra, provision the weights once in the engine environment. The following command selects the model families used for the English acceptance paper.

```sh
hf download opendatalab/PDF-Extract-Kit-1.0 \
  --revision ad64d73c843a04dc6dbfcbca9ba878b4fae795ee \
  --include 'models/Layout/YOLO/doclayout_yolo_docstructbench_imgsz1280_2501.pt' \
    'models/MFD/YOLO/yolo_v8_ft.pt' 'models/MFR/unimernet_hf_small_2503/*' \
    'models/OCR/paddleocr_torch/ch_PP-OCRv5_*' 'models/ReadingOrder/layout_reader/*' \
    'models/OriCls/paddle_orientation_classification/*' 'models/TabCls/paddle_table_cls/*' \
    'models/TabRec/SlanetPlus/*' 'models/TabRec/UnetStructure/*'
```

Use the printed snapshot directory as `mineruModelDir`. The files used in the acceptance run totaled 1.99 GB outside task storage. Other OCR languages can require additional model files. See [the recorded environment and outcomes](TESTING.md).

## Processing and publication

1. Parsing invokes the configured MinerU path for the uploaded PDF in a task-private directory. The adapter requires the resulting v2 page/item structure and referenced images consumed by the existing PartitionAgent. Each referenced local image must exist in the parsed task files.
2. Running Crafter supplies the selected backend through in-memory configuration and invokes the existing CLI. Keys are passed in the process environment rather than generated YAML or JSON files.
3. Original partition, gap, planning, generation, and debug components remain in the engine checkout. The adapter resolves numbered body references such as `Section 5` and `§5.1` against the parsed paper and supplies the matching text to Crafter's evidence validator. A protocol bridge translates Anthropic-style debug tool messages into OpenAI-compatible requests and adapts supported token-limit parameters. For `MiniMax-M3.1-Flash`, plain and tool requests default to `reasoning_effort="low"` so the model can spend more of the output budget on its answer.
4. Engine memory, usage records, parser data, and temporary files remain under private `work/`. Generated-code subprocesses receive an environment with provider credentials removed. Wrapped background writers are awaited before publication.
5. Checked code and selected planning artifacts are published under `outputs/codebase` and `outputs/planning`. The success manifest requires nonempty planned files and expected reproduction/dependency files; an upstream fallback script alone does not mark execution successful.

After credential filtering, generated source such as `codebase/runtime.py` and modules under `codebase/internal/` can be downloaded. Private work files, credential filenames and unsafe links remain excluded. Before completing a PTC task the server verifies every planned file is published and adds the exact download inventory to `crafter-manifest.json` as `published_files`. Older tasks retain their original publication rules.

The adapter does not provide operating-system isolation for the engine's debug tools. Use the restricted laboratory deployment intended for this application.

## Parser and model limitations

- **MinerU:** required for all preprocessing. The CPU Pipeline profile has parsed a 12-page research paper on macOS. Its normalized page content and three figures were consumed by the external Crafter partitioner. The target Linux installation has separate provisioning requirements.
- **Figure analysis:** disabled using the engine's existing `--no-vlm` option in the single-model profile. Enabling the optional VLM stage requires separate configuration and credentials; it is not a required application workflow.
- **Debug:** enabled by default. Set `skipDebug: true` only as an explicit deployment choice. Any package installation attempted by the existing debug implementation uses its selected conda Python.
- **Costs:** arbitrary provider pricing is unknown. Compatibility counters and unknown-price manifests are not billing estimates and do not imply a free run.

## Generic command integration

For a different Crafter entry point, copy `config/server.example.json` and configure separate `preprocess` and `crafter` command/argument arrays. The preprocessing wrapper must invoke MinerU and validate its required v2 output and images. Supply deployment-specific wrapper paths and working directories. Commands run without shell-string interpolation.

Arguments can use `{input}`, `{work}`, `{output}`, `{model}`, `{baseUrl}`, and `{taskId}`; `{node}` selects the current Node executable when used as the command. Set `expectedOutputs` to relative file paths required for success. An empty list still requires at least one publishable file.

| Environment variable | Value |
| --- | --- |
| `CRAFTER_INPUT` | Independent task PDF path |
| `CRAFTER_WORK` | Private processing directory |
| `CRAFTER_OUTPUT` | Directory for publishable artifacts |
| `CRAFTER_MODEL`, `CRAFTER_BASE_URL` | Selected non-secret model settings |
| `CRAFTER_TASK_ID` | Task marker used for execution and recovery |
| `OPENAI_API_KEY`, `CRAFTER_API_KEY` | Current task key in the child environment |

Wrappers must not persist keys in configurations, caches, logs, or outputs. Do not print environments, enable shell tracing, or put keys in command arguments. Keep private parser/runtime files in `CRAFTER_WORK` and publishable artifacts in `CRAFTER_OUTPUT`. Wait for all task descendants; do not detach processes or remove task markers. Shared vLLM services must be managed separately from task subprocesses.

## Restricted deployment

The server binds to loopback. An SSH tunnel can provide encrypted access:

```sh
ssh -L 3000:127.0.0.1:3000 user@lab-server
```

For a restricted HTTPS reverse proxy, forward the configured loopback Host and set `publicOrigin` to the exact browser-facing origin, for example `https://crafter.lab.example`. The application does not trust arbitrary forwarded-protocol headers. Native HTTPS is available through `tlsCert` and `tlsKey`.

Remote endpoints require HTTPS by default. `remoteAllowedHosts` can restrict provider domains; an empty list permits resolvable public HTTPS hosts and rejects private addresses. Administrator-approved internal or tunnel destinations require an explicit allowlist entry. Allowing HTTP additionally requires `allowInsecureRemote: true` and an independently encrypted connection.

## Acceptance status

The acceptance record includes the research PDF, engine revision, CPU configuration, real provider responses and browser/download checks. Target-Linux recovery and the team-managed vLLM endpoint still require their deployment environments. See [Testing and acceptance](TESTING.md).
