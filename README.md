# Crafter Web Interface

Upload a research paper as a PDF, follow Crafter as it generates a codebase, and download the results. **Already have a website address from your team?** Open it in your browser, wait for **Connected** in the upper right, then follow [Submit a paper](#submit-a-paper). The `127.0.0.1` links below open services running on your own machine.

| I want to… | Start here |
| --- | --- |
| View shared task history | [Open the optional history viewer](#optional-shared-task-history) |
| Try the upload and download workflow with a sample PDF | [Run the demo](#run-the-demo) |
| Generate code from a paper on my own machine | [Set up real paper processing](#set-up-real-paper-processing) |

## Get the project

On macOS or Linux, open a terminal in the directory where you keep your projects. With Git installed, run both commands below. Run the remaining commands from inside the cloned repository.

```sh
git clone --branch feature/history-snapshots https://github.com/FangruLinghu/crafter-web-interface.git
cd crafter-web-interface
```

Check that Node.js and npm are available in this terminal.

```sh
node --version
npm --version
```

The first command should print `v22.13.0` or later and the second should print a version number. If you need Node.js, install it with npm, reopen the terminal in the cloned directory and repeat these checks. [Node.js downloads](https://nodejs.org/en/download)

If you use Conda, you can get Node.js and npm by running `conda env create -f environment.yml` and then `conda activate crafter-web`. Once the version checks pass, you can start the site directly.

## Optional shared task history

Complete [Get the project](#get-the-project) once. This branch includes three AlexNet tasks in `examples/shared-history`. One completed with 82 output files. Two failed, with 24 and 0 files respectively. All three have logs. From the repository root, start the read-only viewer.

```sh
npm run history:open -- examples/shared-history
```

Keep the terminal open. Open the address printed after `Read-only Crafter history` (normally [http://127.0.0.1:3001](http://127.0.0.1:3001)). Under **Task history**, select one of the three runs and open **Execution logs** or **Output files**. The viewer works without an API key, MinerU or the original PDFs. It opens the snapshot separately from the history used by `npm start`. Press Ctrl+C in the terminal to close it.

### Share your own history

With the source website running on port 3000, open a second terminal in this branch and run the export command.

```sh
npm run history:export -- ./team.crafter-history
```

This creates a new directory containing the finished tasks, their logs and published files. To select specific runs, append their full task IDs after the directory name. Append `--include-pdfs` if you also want to share the original papers. For a source server on a different address, pass `--url` followed by its URL.

Zip the entire directory and send it to your teammate. After unpacking it, they can run `npm run history:open -- /path/to/team.crafter-history` from this branch. To use a viewer port other than 3001, append `--port` and the port number.

## Run the demo

Complete [Get the project](#get-the-project) once. The demo needs only Node.js and npm. From the cloned directory, run

```sh
npm run demo
```

1. Keep the terminal open. When it prints `Crafter Web Interface`, open the address on that line in your browser (normally [http://127.0.0.1:3000](http://127.0.0.1:3000)).
2. Look for **Connected** in the upper right and the **Demo mode** banner. Click **New task** and use **Choose a PDF** to select [examples/sample-paper.pdf](examples/sample-paper.pdf) from the cloned repository.
3. Under **Remote API**, choose **Custom URL…** and enter `https://192.0.2.1/v1`. Enter `demo-model` for **Model name** and `demo-only` for **API key**. These are example values for the demo. Its scripts generate sample files locally without calling a model.
4. Click **Submit task**. When the task shows **Completed**, open **Output files**. You can preview `generated_code.py` or click **Download ZIP**.

Keep the terminal running while using the site. Press Ctrl+C to stop the demo before starting the real server on the same port.

## Set up real paper processing

Start with [Get the project](#get-the-project). For real generation, obtain the separate `ptc_agent_merged` engine from your team and place it beside the cloned web repository so that `../ptc_agent_merged/requirements.txt` exists. The host also needs Conda and the MinerU weights described below. Visitors to a configured site only need a browser and their provider's API key.

1. Prepare the engine environment. For CPU parsing, the following commands assume the engine is next to this web repository and use the MinerU version tested on macOS. Run them from the web repository root on first setup.

   ```sh
   conda create -n ptc python=3.10 pip
   conda run -n ptc python -m pip install -r ../ptc_agent_merged/requirements.txt 'mineru[pipeline]==2.7.6'
   ```

2. Run `conda activate ptc`, then follow [CPU-only preprocessing](docs/CRAFTER_INTEGRATION.md#cpu-only-preprocessing) to download the Pipeline weights. Save the printed directory path for the next step. It should contain a `models/` folder. Run `conda deactivate` to return to the shell where npm is available.
3. Create the local server config with `cp -n config/ptc.example.json config/server.json`. Set these fields in its `ptc` object.

   | Field | Value for CPU parsing |
   | --- | --- |
   | `repo` | Absolute path to your engine checkout |
   | `condaEnv` | `ptc`, or the name of your prepared engine environment |
   | `condaExecutable` | `conda` if it is on the server's PATH, otherwise its absolute path |
   | `mineruDevice` | `cpu` |
   | `mineruModelDir` | Add this field with the absolute path to the downloaded weights directory |

4. Check that the engine and MinerU can be imported, then start the server. The check prints `"ready": true` on success. If it fails, check the engine path and Conda environment from step 3.

   ```sh
   npm run check:ptc && npm start
   ```

   Keep the terminal open and visit the address printed after `Crafter Web Interface` (normally [http://127.0.0.1:3000](http://127.0.0.1:3000)). When the page shows **Connected**, continue to [Submit a paper](#submit-a-paper). MinerU parses the PDF on the host CPU and the selected remote model handles code generation.

   On later visits, run `npm start` from the same directory and open the printed address again. Restart the server after changing its config.

## Submit a paper

1. Click **New task**, then choose or drop one PDF (up to 75 MB).
2. Under **Remote API**, select the provider in **API Base URL**, then choose a **Model name** available to your account. For example, the **MiniMax (International)** preset uses `https://api.minimax.io/v1` and offers `MiniMax-M3.1-Flash`. For another OpenAI-compatible service, choose **Custom URL…** and enter its HTTPS base URL and exact model ID.
3. Paste the provider's API key into **API key** and click **Submit task**. Paste the key itself, omitting the `Bearer` prefix. Keys are held in memory for the task.
4. Select the run in **Task history** and open **Execution logs**. The server runs one task at a time. A queued task waits its turn, then moves through PDF parsing and code generation. You can close the browser and reopen it while the server continues running.

## Get results and manage history

- **Completed** means the server verified and published the expected files. Open **Output files** to preview text, download one file, or choose **Download ZIP** for all published outputs. Use **Execution logs** to see which commands the debugger actually ran. Reproducing the paper's training or evaluation results requires running the relevant experiments.
- **Failed** shows where execution stopped. Open **Execution logs** for the error or choose **Download logs**. If any files were safely published, they appear under **Output files** as partial results.
- To try a paper again, click **Rerun**, re-enter your API key and click **Create new task**. The new run reuses the PDF and gets its own logs and outputs. **Withdraw** removes a queued task. **Delete** permanently removes a finished task and its retained files after confirmation.
- The server stores task history, logs and files on disk. With the supplied configs, real runs use `var/ptc/` and demo runs use `var/demo/`. Reopening the same server shows its saved history. Everyone with access to that server shares the same history and deletion controls.

## Reference

[Engine integration and CPU setup](docs/CRAFTER_INTEGRATION.md) · [HTTP API](docs/API.md) · [Tests and acceptance](docs/TESTING.md)
