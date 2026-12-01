# Changelog

## 0.2.0

- Added a Node.js and SQLite web app for submitting research PDFs, following live logs and reopening past runs. Reruns keep separate logs and files.
- Integrated the external Crafter engine and MinerU. The CPU Pipeline can parse PDFs without a GPU. Provider and model presets include MiniMax, and the form also accepts custom OpenAI-compatible endpoints.
- Added file previews, individual downloads and ZIP archives. Failed tasks retain their logs and any published partial outputs.
- Added a task progress indicator and a failed-task count. The progress indicator records where a failed task stopped, with an automatic migration to database schema version 2.
- Improved interface text contrast and readability, simplified the demo banner, and labeled the actions for withdrawing queued tasks and deleting finished tasks.
- Added sequential scheduling, runtime and storage limits, restart handling, and credential filtering for retained logs.
- Included an offline demo with a sample PDF, configuration examples, and instructions for hosting the site or viewing the optional shared task history.

The testing guide lists the remaining deployment checks. [Deployment acceptance](docs/TESTING.md#deployment-acceptance)
