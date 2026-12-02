import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';

async function until(read, description) {
  const end = Date.now() + 15_000;
  do {
    const result = await read();
    if (result) return result;
    await delay(50);
  } while (Date.now() < end);
  throw new Error('Timed out waiting for ' + description);
}

// Capture network events in both the page and its dedicated import workers.
function openBrowser(profile, onEvent) {
  const child = spawn(process.env.GGUF_BROWSER, ['--headless=new', '--disable-background-networking',
    '--disable-extensions', '--disable-sync', '--no-first-run', '--no-default-browser-check',
    '--proxy-server=http://offline-verifier.invalid:80', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
    '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank'],
    { stdio: 'ignore', windowsHide: true });
  const pending = new Map();
  let sequence = 0, socket, closed;
  const exited = new Promise(resolve => child.once('close', resolve));
  function disconnect(error) {
    if (closed) return;
    closed = error;
    for (const response of pending.values()) response.reject(error);
    pending.clear();
  }
  child.once('error', disconnect);
  child.once('close', (code, signal) => disconnect(new Error('Browser closed (' + (signal ?? code) + ').')));
  const ready = (async () => {
    const endpoint = await until(async () => {
      if (closed) throw closed;
      const file = await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '');
      const [port, path] = file.trim().split(/\r?\n/);
      if (/^\d{1,5}$/.test(port) && /^\/devtools\/browser\/[\w-]+$/.test(path)) return 'ws://127.0.0.1:' + port + path;
    }, 'private browser endpoint');
    socket = new WebSocket(endpoint);
    await once(socket, 'open', { signal: AbortSignal.timeout(5000) });
    socket.addEventListener('close', () => disconnect(new Error('Browser disconnected.')));
    socket.addEventListener('message', ({ data }) => {
      const message = JSON.parse(data);
      const response = pending.get(message.id);
      if (response) {
        pending.delete(message.id);
        if (message.error) response.reject(new Error(message.error.message));
        else response.resolve(message.result);
      } else if (message.method) onEvent(message);
    });
  })();
  async function call(method, params = {}, sessionId) {
    await ready;
    if (closed) throw closed;
    return new Promise((resolve, reject) => {
      const id = ++sequence;
      const timer = setTimeout(() => { pending.delete(id); reject(new Error('Timed out: ' + method)); }, 15_000);
      pending.set(id, {
        resolve(value) { clearTimeout(timer); resolve(value); },
        reject(error) { clearTimeout(timer); reject(error); },
      });
      socket.send(JSON.stringify({ id, method, params, sessionId }));
    });
  }
  async function close() {
    if (socket?.readyState === WebSocket.OPEN) {
      await Promise.race([call('Browser.close').catch(() => {}), delay(500)]);
      socket.close();
    }
    if (child.exitCode === null) await Promise.race([exited, delay(1500)]);
    if (child.exitCode === null) { child.kill(); await Promise.race([exited, delay(1500)]); }
  }
  return { call, close };
}

// Generate a real standalone report with disposable, deterministic model files.
async function fixture(scratch) {
  const paths = ['weights/Q4-00001-of-00002.gguf', 'weights/Q4-00002-of-00002.gguf', 'vision/mmproj.gguf'];
  const root = join(scratch, 'model');
  const corrupt = join(scratch, 'damaged');
  await Promise.all(['weights', 'vision'].map(dir => mkdir(join(root, dir), { recursive: true })));
  await mkdir(corrupt);
  const contents = [Buffer.alloc(2 * 1024 * 1024 + 73, 31), Buffer.from('small second shard'), Buffer.from('projector')];
  const siblings = [];
  const disk = [];
  for (const [i, path] of paths.entries()) {
    const data = contents[i];
    const file = join(root, path);
    disk.push(file);
    await writeFile(file, data);
    const sibling = { rfilename: path, size: data.length };
    if (i < 2) sibling.lfs = { size: data.length, sha256: createHash('sha256').update(data).digest('hex') };
    siblings.push(sibling);
  }
  const damaged = join(corrupt, 'Q4-00001-of-00002.gguf');
  const short = join(corrupt, 'Q4-00002-of-00002.gguf');
  const changed = Buffer.from(contents[0]);
  changed[changed.length - 1] ^= 1;
  await writeFile(damaged, changed);
  await writeFile(short, contents[1].subarray(1));
  const metadata = join(scratch, 'metadata.json');
  const html = join(scratch, 'review.html');
  await writeFile(metadata, JSON.stringify({ id: 'example/test', sha: 'a'.repeat(40), siblings }));
  const cli = fileURLToPath(new URL('../gguf_budget.py', import.meta.url));
  const result = spawnSync('python', ['-B', cli, 'plan', '--metadata', metadata, '--free-gib', '1', '--html', html],
    { windowsHide: true, encoding: 'utf8', timeout: 10_000 });
  if (result.error) throw result.error;
  assert.equal(result.status, 0, result.stderr);
  return { paths, disk, root, damaged, short, html };
}

test('offline verifier checks the selected local files in a real browser', { timeout: 90_000 }, async t => {
  assert.ok(process.env.GGUF_BROWSER, 'Set GGUF_BROWSER to a Chrome or Edge executable.');
  const parent = await realpath(tmpdir());
  const scratch = await mkdtemp(join(parent, 'gguf-browser-'));
  const profile = join(scratch, 'profile');
  let browser;
  t.after(async () => {
    try { await browser?.close(); } finally {
      assert.equal(dirname(scratch), parent);
      await rm(scratch, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    }
  });
  const { paths, disk, root, damaged, short, html } = await fixture(scratch);
  await mkdir(profile);
  const requests = [], errors = [];
  let pauseWorkers = false, pausedWorker, workerCount = 0;
  browser = openBrowser(profile, ({ method, params }) => {
    if (method === 'Network.requestWillBeSent' && /^(https?|wss?):/i.test(params.request.url)) requests.push(params.request.url);
    if (method === 'Network.webSocketCreated') requests.push(params.url);
    if (method === 'Runtime.exceptionThrown') errors.push(params.exceptionDetails.text);
    if (method === 'Target.attachedToTarget' && params.waitingForDebugger) {
      (async () => {
        await browser.call('Network.enable', {}, params.sessionId);
        await browser.call('Runtime.enable', {}, params.sessionId);
        if (params.targetInfo.type === 'worker') {
          workerCount++;
          if (pauseWorkers) { pausedWorker = params.sessionId; return; }
        }
        await browser.call('Runtime.runIfWaitingForDebugger', {}, params.sessionId);
      })().catch(error => errors.push(error.message));
    }
  });
  const { targetId } = await browser.call('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await browser.call('Target.attachToTarget', { targetId, flatten: true });
  const call = (method, params) => browser.call(method, params, sessionId);
  await Promise.all(['Page.enable', 'Runtime.enable', 'Network.enable', 'DOM.enable'].map(method => call(method)));
  await call('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await call('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: true, flatten: true });
  async function evaluate(expression) {
    const result = await call('Runtime.evaluate', { expression, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? 'Page evaluation failed.');
    return result.result.value;
  }
  const click = selector => evaluate('document.querySelector(' + JSON.stringify(selector) + ').click()');
  const label = selector => evaluate('document.querySelector(' + JSON.stringify(selector) + ').textContent');
  async function change(selector, value, type = 'change') {
    return evaluate(`(() => {
      const field = document.querySelector(${JSON.stringify(selector)});
      field.value = ${JSON.stringify(value)};
      field.dispatchEvent(new Event(${JSON.stringify(type)}, { bubbles: true }));
    })()`);
  }
  async function select(selector, files) {
    const { root } = await call('DOM.getDocument');
    const { nodeId } = await call('DOM.querySelector', { nodeId: root.nodeId, selector });
    await call('DOM.setFileInputFiles', { nodeId, files });
  }
  const rows = () => evaluate(`Object.fromEntries(Array.from(document.querySelectorAll('#verify-rows tr[data-result]'),
    row => [row.cells[0].textContent.trim(), row.dataset.result]))`);
  async function verdicts(codes) {
    await until(async () => {
      const current = await rows();
      return paths.every((path, i) => current[path] === codes[i]) &&
        await evaluate('document.querySelector("#verify-cancel").hidden');
    }, 'file verdicts: ' + codes.join(', '));
  }
  await call('Page.navigate', { url: pathToFileURL(html).href });
  await until(() => evaluate('document.readyState === "complete" && !!document.querySelector(".pick-set")'), 'offline report');
  assert.equal(await evaluate('document.documentElement.lang'), 'en');
  assert.ok(await evaluate('document.querySelector("#language").getClientRects().length > 0'));
  await click('input.pick-set[type=radio]');
  await click('input.pick-set[type=checkbox]');
  await until(() => evaluate('!document.querySelector("#verification").hidden'), 'verification panel');

  await select('#verify-files', [damaged, disk[1], disk[2]]);
  await verdicts(['wrong-digest', 'matched', 'size-only']);
  assert.match(await label('#verify-status'), /^Finished/);
  assert.ok(workerCount > 0, 'Observed a hashing worker while checking the changed byte.');

  const englishTitle = await label('h1');
  await change('#free-gib', '0.75', 'input');
  await change('#reserve-gib', '0.125', 'input');
  const usable = await label('#usable');
  assert.equal(usable, '0.63 GiB');
  pauseWorkers = true;
  await select('#verify-folder', [root]);
  await until(() => pausedWorker, 'worker paused during folder verification');
  const folderWorker = pausedWorker;
  const workersDuringFolderCheck = workerCount;
  const checkingStatus = await label('#verify-status');
  assert.match(checkingStatus, /^Checking /);
  assert.match(checkingStatus, /Q4-00001-of-00002\.gguf/);
  await change('#language', 'zh-CN');
  assert.equal(await evaluate('document.documentElement.lang'), 'zh-CN');
  assert.notEqual(await label('h1'), englishTitle);
  assert.equal(await label('h1'), 'GGUF 下载规划');
  assert.match(await label('#verify-status'), /^正在校验第/u);
  assert.match(await label('#verify-status'), /Q4-00001-of-00002\.gguf/);
  assert.deepEqual(await evaluate(`[
    document.querySelector('#free-gib').value,
    document.querySelector('#reserve-gib').value,
    document.querySelectorAll('.pick-set:checked').length,
    document.querySelector('#verify-cancel').hidden
  ]`), ['0.75', '0.125', 2, false]);
  assert.equal(await label('#usable'), usable);
  assert.equal(workerCount, workersDuringFolderCheck);
  assert.equal(pausedWorker, folderWorker);
  pauseWorkers = false;
  pausedWorker = undefined;
  await browser.call('Runtime.runIfWaitingForDebugger', {}, folderWorker);
  await verdicts(['matched', 'matched', 'size-only']);
  assert.equal(workerCount, workersDuringFolderCheck, 'Changing language did not restart hashing.');
  assert.match(await label('#verify-status'), /^校验完成/u);
  assert.match(await label('#verify-rows tr[data-result="matched"] td:last-child'), /SHA-256 一致/u);
  assert.match(await label('#verify-rows tr[data-result="size-only"] td:last-child'), /仅核对大小/u);
  assert.ok(await evaluate('document.documentElement.scrollWidth <= document.documentElement.clientWidth'));
  await change('#language', 'en');
  assert.equal(await evaluate('document.documentElement.lang'), 'en');
  assert.equal(await label('h1'), englishTitle);
  assert.match(await label('#verify-status'), /^Finished/);
  assert.match(await label('#verify-rows tr[data-result="matched"] td:last-child'), /SHA-256 matched/);
  await verdicts(['matched', 'matched', 'size-only']);
  assert.equal(workerCount, workersDuringFolderCheck);

  const workersAfterMatching = workerCount;
  await select('#verify-files', [damaged, disk[0], short]);
  await verdicts(['ambiguous', 'wrong-size', 'missing']);
  await change('#language', 'zh-CN');
  assert.match(await label('#verify-rows tr[data-result="ambiguous"] td:last-child'), /文件名有歧义/u);
  const sizeVerdict = await label('#verify-rows tr[data-result="wrong-size"] td:last-child');
  assert.match(sizeVerdict, /大小不符.*17 B.*18 B/u);
  assert.doesNotMatch(sizeVerdict, /expected/);
  await change('#language', 'en');
  assert.equal(workerCount, workersAfterMatching);

  // Hold a new worker before its first instruction. Cancellation must not revive its results.
  pauseWorkers = true;
  await select('#verify-files', [damaged, disk[1]]);
  await until(() => pausedWorker, 'paused hash worker');
  await click('#verify-cancel');
  await until(() => evaluate('document.querySelector("#verify-status").textContent.startsWith("Cancelled")'), 'cancelled verification');
  pauseWorkers = false;
  await select('#verify-files', [disk[2]]);
  await verdicts(['missing', 'missing', 'size-only']);
  await evaluate('location.hash = "#zh-CN"');
  await until(() => evaluate('document.documentElement.lang === "zh-CN"'), 'language fragment change');
  assert.match(await label('#verify-status'), /^校验完成/u);
  assert.equal((await rows())[paths[2]], 'size-only');

  const chineseHtml = join(scratch, 'review-zh.html');
  await writeFile(chineseHtml, await readFile(html));
  const chineseUrl = pathToFileURL(chineseHtml);
  chineseUrl.hash = 'zh-CN';
  await call('Page.navigate', { url: chineseUrl.href });
  await until(() => evaluate('document.readyState === "complete" && document.documentElement.lang === "zh-CN"'),
    'Chinese deep link on a fresh local report');
  assert.equal(await label('h1'), 'GGUF 下载规划');
  assert.equal(await evaluate('document.querySelector("#language").value'), 'zh-CN');
  assert.ok(await evaluate('document.querySelector("#verification").hidden'));
  assert.deepEqual(requests, []);
  assert.deepEqual(errors, []);
});
