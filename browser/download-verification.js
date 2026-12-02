function createDownloadVerification(workerSource, text) {
  const el = id => document.getElementById(id);
  const panel = el('verification'), output = el('verify-status'), table = el('verify-results');
  const fileInput = el('verify-files'), folderInput = el('verify-folder');
  const previous = el('verify-prev'), next = el('verify-next'), cancel = el('verify-cancel');
  const pageSize = 50;
  let members = [], results = [], page = 0, active = null;
  let renderMessage = () => '';
  const visible = new Map();
  const pause = () => new Promise(resolve => setTimeout(resolve, 0));

  function announce(render) {
    renderMessage = render;
    output.textContent = renderMessage();
  }
  function display(row, result) {
    row.dataset.result = result?.state || 'pending';
    const label = text('verify-' + row.dataset.result);
    row.cells[1].textContent = result?.note ? label + ' · ' + text(result.note, result.values) : label;
  }
  function renderPage() {
    const start = page * pageSize, end = Math.min(start + pageSize, members.length);
    const fragment = document.createDocumentFragment();
    visible.clear();
    for (let i = start; i < end; i++) {
      const row = document.createElement('tr');
      row.insertCell().textContent = members[i].path;
      row.insertCell();
      display(row, results[i]);
      visible.set(i, row);
      fragment.append(row);
    }
    el('verify-rows').replaceChildren(fragment);
    el('verify-range').textContent = text('verify-range', {start: start + 1, end, total: members.length});
    previous.disabled = page === 0;
    next.disabled = end >= members.length;
    el('verify-pages').hidden = members.length <= pageSize;
  }
  previous.addEventListener('click', () => { if (page > 0) { page--; renderPage(); } });
  next.addEventListener('click', () => {
    if ((page + 1) * pageSize < members.length) { page++; renderPage(); }
  });
  function mark(index, state, note, values) {
    results[index] = {state, note, values};
    const row = visible.get(index);
    if (row) display(row, results[index]);
  }
  function closeWorker(job) {
    if (job.worker) job.worker.terminate();
    if (job.url) URL.revokeObjectURL(job.url);
    job.worker = job.url = null;
    if (job.finishHash) job.finishHash(null);
  }
  function reset() {
    const old = active;
    active = null;
    if (old) closeWorker(old);
    results = [];
    page = 0;
    visible.clear();
    el('verify-rows').replaceChildren();
    table.hidden = cancel.hidden = true;
    announce(() => '');
  }
  cancel.addEventListener('click', () => {
    reset();
    announce(() => text('verify-cancelled'));
    fileInput.focus();
  });

  function digest(job, file, progress) {
    if (job.workerFailed) return Promise.resolve(null);
    try {
      if (!job.worker) {
        job.url = URL.createObjectURL(new Blob([workerSource], {type:'text/javascript'}));
        job.worker = new Worker(job.url);
      }
    } catch {
      job.workerFailed = true;
      closeWorker(job);
      return Promise.resolve(null);
    }
    return new Promise(resolve => {
      const worker = job.worker;
      job.finishHash = value => {
        job.finishHash = null;
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        resolve(value);
      };
      worker.onmessage = ({data}) => {
        if (active !== job) return;
        if (data?.type === 'progress') progress(data.bytes);
        else if (data?.type === 'done' && /^[0-9a-f]{64}$/.test(data.sha256)) job.finishHash(data.sha256);
        else job.finishHash(null);
      };
      worker.onerror = worker.onmessageerror = () => {
        job.workerFailed = true;
        closeWorker(job);
      };
      try { worker.postMessage({type:'hash', file}); }
      catch { closeWorker(job); }
    });
  }
  const basename = path => path.slice(path.lastIndexOf('/') + 1);
  async function verify(chosen, folder) {
    reset();
    const job = {worker:null, url:null, finishHash:null, workerFailed:false};
    active = job;
    cancel.hidden = table.hidden = false;
    renderPage();
    announce(() => text('verify-starting'));
    const expected = new Map(), local = new Map();
    const matchKey = path => folder ? path : basename(path);
    for (const member of members) {
      const key = matchKey(member.path);
      expected.set(key, (expected.get(key) || 0) + 1);
    }
    for (let i = 0; i < chosen.length; i++) {
      if (i && i % 512 === 0) { await pause(); if (active !== job) return; }
      const file = chosen[i], relative = file.webkitRelativePath || '';
      const slash = relative.indexOf('/');
      const key = folder ? (slash > 0 ? relative.slice(slash + 1) : '') : file.name;
      if (expected.has(key)) local.set(key, local.has(key) ? null : file);
    }
    chosen = null;
    const counts = new Map();
    for (let i = 0; i < members.length; i++) {
      if (i && i % 256 === 0) { await pause(); if (active !== job) return; }
      const member = members[i], key = matchKey(member.path), file = local.get(key);
      let state, note, values;
      if (expected.get(key) > 1) {
        state = 'ambiguous';
        note = 'verify-shared-name';
      } else if (file === null) {
        state = 'ambiguous';
        note = folder ? 'verify-shared-path' : 'verify-local-duplicate';
      } else if (!file) {
        state = 'missing';
      } else if (!Number.isSafeInteger(file.size) || file.size < 0) {
        state = 'unreadable';
        note = 'verify-size-unreadable';
      } else if (BigInt(file.size) !== BigInt(member.size)) {
        state = 'wrong-size';
        note = 'verify-size-diff';
        values = {actual: file.size.toLocaleString('en-US'), expected: BigInt(member.size).toLocaleString('en-US')};
      } else if (!member.sha) {
        state = 'size-only';
        note = 'verify-no-sha';
      } else {
        mark(i, 'checking');
        const position = {index: i + 1, total: members.length, path: member.path};
        announce(() => text('verify-progress', position));
        let updated = -Infinity;
        const sha = await digest(job, file, bytes => {
          if (performance.now() - updated < 250 || !Number.isSafeInteger(bytes)) return;
          updated = performance.now();
          const progress = {bytes: bytes.toLocaleString('en-US'), total: file.size.toLocaleString('en-US')};
          announce(() => text('verify-progress', position) + ' · ' + text('verify-progress-bytes', progress));
        });
        if (active !== job) return;
        state = sha === null ? 'unreadable' : sha === member.sha ? 'matched' : 'wrong-digest';
      }
      mark(i, state, note, values);
      counts.set(state, (counts.get(state) || 0) + 1);
    }
    closeWorker(job);
    active = null;
    cancel.hidden = true;
    announce(() => {
      const totals = [...counts].map(([state, count]) =>
        text('verify-result-count', {count, result: text('verify-' + state)}));
      return text('verify-done', {results: totals.join(' · ')});
    });
  }
  function pick(input, folder) {
    input.addEventListener('change', () => {
      if (!members.length || !input.files.length) return;
      const chosen = Array.from(input.files);
      input.value = '';
      verify(chosen, folder);
    });
  }
  pick(fileInput, false);
  pick(folderInput, true);
  el('verify-folder-label').hidden = !('webkitdirectory' in folderInput);
  return {
    refreshLanguage() {
      if (!table.hidden) renderPage();
      output.textContent = renderMessage();
    },
    setSelection(files) {
      reset();
      members = files;
      panel.hidden = !files.length;
    }
  };
}
