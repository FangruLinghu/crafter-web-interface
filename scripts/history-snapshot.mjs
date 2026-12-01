import { createWriteStream } from 'node:fs';
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { allowedSegments, TaskFiles } from '../src/files.js';
import { startServer } from '../src/server.js';

const format = 'crafter-history-v1';

export async function exportHistory({ url, directory, ids = [], includePdfs = false }) {
  async function get(path) {
    const response = await fetch(new URL(path, url), { redirect: 'error' });
    if (!response.ok) throw new Error(`GET ${path} returned HTTP ${response.status}`);
    return response;
  }
  async function download(path, destination, size) {
    const response = await get(path);
    const output = createWriteStream(destination, { flags: 'wx', mode: 0o600 });
    await pipeline(response.body, output);
    if (output.bytesWritten !== size) throw new Error('The downloaded file size changed during export.');
  }

  const { tasks } = await (await get('/api/tasks')).json();
  const selected = tasks.filter(task => ['Completed', 'Failed'].includes(task.status) && (!ids.length || ids.includes(task.id)));
  if (ids.some(id => !selected.some(task => task.id === id))) throw new Error('A selected task is missing or still running.');
  if (!selected.length) throw new Error('No finished tasks to export.');
  const files = new TaskFiles({ dataDir: directory });
  // An exclusive, fresh destination keeps existing exports and live task data intact.
  await mkdir(directory, { mode: 0o700 });
  try {
    let logMaxBytes = 512;
    for (const task of selected) {
      const paths = await files.initTask(task.id);
      const prefix = `/api/tasks/${task.id}`;
      const { text } = await (await get(prefix + '/logs')).json();
      await writeFile(paths.log, text, { flag: 'wx', mode: 0o600 });
      logMaxBytes = Math.max(logMaxBytes, Buffer.byteLength(text));
      if (includePdfs) await download(prefix + '/pdf', paths.input, task.pdfBytes);
      const listing = await (await get(prefix + '/outputs')).json();
      if (listing.unavailableReason) continue;
      for (const entry of listing.files) {
        if (!allowedSegments(entry.path, true)) throw new Error('Unexpected published file path.');
        const target = join(paths.output, entry.path);
        await mkdir(dirname(target), { recursive: true, mode: 0o700 });
        await download(prefix + '/file?path=' + encodeURIComponent(entry.path), target, entry.size);
      }
      await writeFile(join(paths.work, 'outputs-sanitized'), 'v2', { flag: 'wx', mode: 0o600 });
    }
    const manifest = { format, includesPdfs: includePdfs, logMaxBytes, tasks: selected };
    await writeFile(join(directory, 'history.json'), JSON.stringify(manifest, null, 2), { flag: 'wx', mode: 0o600 });
    return selected.length;
  } catch (error) {
    await rm(directory, { recursive: true, force: true });
    throw error;
  }
}

export async function openHistory(directory, port = 3001) {
  const dataDir = resolve(directory);
  const snapshot = JSON.parse(await readFile(join(dataDir, 'history.json'), 'utf8'));
  if (snapshot?.format !== format || !Array.isArray(snapshot.tasks) || typeof snapshot.includesPdfs !== 'boolean') {
    throw new Error('Unrecognized Crafter history snapshot.');
  }
  return startServer({ config: { dataDir, port, logMaxBytes: snapshot.logMaxBytes }, historySnapshot: snapshot });
}

async function main() {
  const [command, ...args] = process.argv.slice(2);
  const options = command === 'export'
    ? { 'include-pdfs': { type: 'boolean' }, url: { type: 'string', default: 'http://127.0.0.1:3000' } }
    : { port: { type: 'string', default: '3001' } };
  const { values, positionals: [directory, ...ids] } = parseArgs({ args, options, allowPositionals: true });
  if (!directory || !['open', 'export'].includes(command) || (command === 'open' && ids.length)) {
    throw new Error('Usage: history:export -- DIRECTORY [TASK_ID ...] [--include-pdfs] [--url URL], or history:open -- DIRECTORY [--port PORT]');
  }
  if (command === 'export') {
    const count = await exportHistory({ url: values.url, directory: resolve(directory), ids, includePdfs: values['include-pdfs'] });
    console.log(`Exported ${count} finished tasks to ${resolve(directory)}`);
  } else {
    const app = await openHistory(resolve(directory), Number(values.port));
    console.log(`Read-only Crafter history: ${app.url}`);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
