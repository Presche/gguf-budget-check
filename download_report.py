"""Build a self-contained disk planning report from a GGUF file inventory."""

import base64
import hashlib
from html import escape
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote

from download_manifest import validate_manifest


GIB = 1 << 30
STATUS = {"fits": "Fits", "shortfall": "Short on disk", "unknown": "Unknown"}
ISSUES = {
    "conflicting_shard_counts": "The filenames disagree on the expected number of shards.",
    "duplicate_shard": "More than one entry claims the same shard number.",
    "invalid_shard": "A shard filename has an invalid index or count.",
    "missing_shards": "The inventory contains an incomplete shard set.",
    "duplicate_file": "This file appears more than once in the inventory.",
    "conflicting_size": "The inventory lists conflicting byte sizes for a file.",
    "invalid_size": "A listed file size is invalid.",
    "invalid_sha256": "A listed SHA-256 digest is invalid.",
    "unknown_size": "The inventory does not include the size of every file.",
}


def _quantity(size):
    if size < GIB // 100:
        return f"{size:,} B"
    hundredths = (size * 100 + GIB // 2) // GIB
    whole, fraction = divmod(hundredths, 100)
    return f"{whole:,}.{fraction:02d} GiB"


def _input_value(size, reserve=False):
    # Invert conservative capacity rounding when the bytes came from a CLI value.
    nano = (size * 10**9 + (0 if reserve else GIB - 1)) // GIB
    whole, fraction = divmod(nano, 10**9)
    return f"{whole}.{fraction:09d}".rstrip("0").rstrip(".")


def _field(label, field_id, size, reserve=False):
    value = _input_value(size, reserve)
    return (f'<label for="{field_id}">{label}<span class="amount"><input id="{field_id}" '
            f'inputmode="decimal" maxlength="22" value="{value}" data-bytes="{size}" '
            f'title="{size:,} bytes" readonly><span>GiB</span></span></label>')


def _selection(item, plan):
    if item["verdict"] == "unknown" or item["issues"] or item["total_bytes"] is None:
        return [], "Resolve the inventory warnings before selecting this set."
    files = [{"path": file["path"], "size_bytes": file["size_bytes"], "sha256": file.get("sha256")}
             for file in item["files"]]
    try:
        result = validate_manifest({"schema_version": 1, "repo_id": plan["repo_id"], "revision": plan["revision"],
                                    "files": files})
    except ValueError as error:
        return [], str(error)
    return result["files"], ""


def _choice(item, pinned_url, plan, primary, path_order):
    total = item["total_bytes"]
    status = item["verdict"]
    delta = ""
    if status == "fits":
        delta = _quantity(item["remaining_bytes"]) + " left"
    elif status == "shortfall":
        delta = _quantity(item["shortfall_bytes"]) + " short"
    size = "Size unknown" if total is None else _quantity(total)
    data_size = "" if total is None else str(total)
    items = item["files"]
    valid_files, problem = _selection(item, plan)
    validated = {file["path"]: file for file in valid_files}
    n_files = f'{len(items)} {"file" if len(items) == 1 else "files"}'
    notes = [ISSUES.get(issue, str(issue).replace("_", " ")) for issue in item["issues"]]
    if item.get("missing_parts"):
        notes.insert(0, f'Missing shards: {item["missing_parts"]}')
    warnings = "".join(f'<li>{escape(note)}</li>' for note in notes)
    warning_block = f'<ul class="warnings">{warnings}</ul>' if notes else ""
    file_rows = []
    for file in items:
        path = file["path"]
        display_path = f'<bdi>{escape(path)}</bdi>'
        if pinned_url and all(part not in {"", ".", ".."} for part in path.split("/")):
            url = escape(pinned_url + quote(path, safe="/"), quote=True)
            display_path = f'<a href="{url}" target="_blank" rel="noopener noreferrer">{display_path}</a>'
        exact = file["size_bytes"]
        file_size = "Unknown" if exact is None else f"{exact:,}"
        attributes = ""
        if path in validated:
            file = validated[path]
            folded = "/".join(unicodedata.normalize("NFC", part).casefold() for part in path.split("/"))
            attributes = (f' data-order="{path_order[path]}" data-key="{escape(folded)}"'
                          f' data-bytes="{file["size_bytes"]}" data-sha="{escape(file["sha256"] or "")}"')
        file_rows.append(f'<tr{attributes}><td>{display_path}</td><td>{file_size}</td></tr>')
    control = "radio" if primary else "checkbox"
    action = "Use as main model" if primary else "Include auxiliary files"
    name_attr = ' name="primary-choice"' if primary else ""
    disabled = " disabled" if problem else ""
    problem_text = f'<span class="why-disabled">{escape(problem)}</span>' if problem else ""
    picker = (f'<div class="picker" hidden><label><input class="pick-set" type="{control}"{name_attr}{disabled}>'
              f'{action}<span class="sr-only"> · {escape(item["name"])}</span></label>{problem_text}</div>')
    return (
        f'<details class="choice" name="selected-gguf" data-size="{data_size}" '
        f'data-known="{int(status != "unknown" and total is not None)}" data-status="{status}">'
        '<summary><span class="identity">'
        f'<strong class="name"><bdi>{escape(item["name"])}</bdi></strong>'
        f'<small>{n_files} · {size}</small></span>'
        f'<span class="decision"><span class="badge">{STATUS[status]}</span>'
        f'<small class="delta">{delta}</small></span></summary>'
        f'<div class="file-list">{picker}{warning_block}<table><caption>Files in this set</caption>'
        '<thead><tr><th scope="col">Relative path</th><th scope="col">Bytes</th></tr></thead>'
        f'<tbody>{"".join(file_rows)}</tbody></table></div></details>'
    )


_SCRIPT = r"""
(() => {
  const el = id => document.getElementById(id);
  const free = el('free-gib'), reserve = el('reserve-gib');
  const gib = 1n << 30n, max = (1n << 63n) - 1n;
  const groups = [...document.querySelectorAll('.sets')].map(section => ({
    section, rows: [...section.querySelectorAll('.choice')]
  }));
  const labels = {fits:'Fits',shortfall:'Short on disk',unknown:'Unknown',unset:'Awaiting budget'};
  const selection = el('selection');
  const verification = createDownloadVerification(DOWNLOAD_VERIFIER_WORKER);
  let main = null;
  const auxiliaries = new Set();
  let files = [], total = 0n, collision = false;
  function bytes(field, roundUp) {
    const value = field.value.trim();
    if (value === field.defaultValue) return BigInt(field.dataset.bytes);
    if (!/^\d+(?:\.\d{1,9})?$/.test(value) || value.length > 22) return null;
    const [whole, digits = ''] = value.split('.');
    const scale = 10n ** BigInt(digits.length);
    const n = BigInt(whole) * gib + (BigInt(digits || '0') * gib + (roundUp ? scale - 1n : 0n)) / scale;
    return n <= max ? n : null;
  }
  function quantity(size) {
    if (size < gib / 100n) return size.toLocaleString('en-US') + ' B';
    const h = (size * 100n + gib / 2n) / gib;
    return (h / 100n).toLocaleString('en-US') + '.' + String(h % 100n).padStart(2,'0') + ' GiB';
  }
  // The Python validator supplies canonical component keys and path sort order.
  function compatiblePath(tree, path, folded) {
    const names = path.split('/'), keys = folded.split('/');
    for (let i = 0; i < names.length; i++) {
      const directory = i + 1 < names.length;
      let child = tree.get(keys[i]);
      if (child && (child.name !== names[i] || Boolean(child.children) !== directory)) return false;
      if (!child) {
        child = {name:names[i],children:directory ? new Map() : null};
        tree.set(keys[i], child);
      }
      tree = child.children;
    }
    return true;
  }
  function selectedBudget() {
    let message;
    if (collision) message = 'Some selected paths conflict on disk. Change your selection.';
    else if (!main) message = 'Open a model file set and choose it as the main model.';
    else {
      const capacity = bytes(free,false), keep = bytes(reserve,true);
      if (capacity === null || keep === null) message = 'Enter a valid budget to compare this selection.';
      else {
        const change = capacity - keep - total;
        message = change < 0n ? 'Short on disk · ' + quantity(-change) + ' short' :
          'Fits · ' + quantity(change) + ' left after reserve';
      }
    }
    el('selection-status').textContent = message;
  }
  function selectFiles() {
    total = 0n;
    collision = false;
    const roots = new Map(), unique = new Map(), fragment = document.createDocumentFragment();
    const picked = main ? [main,...auxiliaries] : [...auxiliaries];
    for (const choice of picked) {
      const title = document.createElement('h3'), list = document.createElement('ul');
      title.textContent = choice.querySelector('.name').textContent;
      for (const row of choice.querySelectorAll('tr[data-bytes]')) {
        const path = row.querySelector('bdi').textContent;
        const {bytes:size, sha, order, key} = row.dataset;
        if (!compatiblePath(roots,path,key)) collision = true;
        const prior = unique.get(path);
        if (!prior) {
          unique.set(path,{path,size,sha,order:Number(order)});
          total += BigInt(size);
        } else if (prior.size !== size || prior.sha !== sha) {
          collision = true;
        }
        const item = document.createElement('li');
        item.textContent = path;
        list.append(item);
      }
      fragment.append(title,list);
    }
    files = [...unique.values()].sort((a,b) => a.order - b.order);
    el('selected-paths').replaceChildren(fragment);
    const size = el('selection-total');
    size.hidden = !picked.length || collision;
    size.textContent = files.length + (files.length === 1 ? ' file' : ' files') + ' · ' + quantity(total);
    size.title = total.toLocaleString('en-US') + ' bytes';
    el('download-list').disabled = !main || collision;
    verification.setSelection(main && !collision ? files : []);
    el('clear-selection').disabled = !picked.length;
    selectedBudget();
  }
  selection.hidden = false;
  for (const picker of document.querySelectorAll('.picker')) picker.hidden = false;
  el('choices').addEventListener('change', event => {
    const input = event.target;
    if (!input.matches('.pick-set') || input.disabled) return;
    const choice = input.closest('.choice');
    if (input.type === 'radio') main = choice;
    else if (input.checked) auxiliaries.add(choice);
    else auxiliaries.delete(choice);
    selectFiles();
  });
  el('clear-selection').addEventListener('click', () => {
    if (main) main.querySelector('.pick-set').checked = false;
    for (const row of auxiliaries) row.querySelector('.pick-set').checked = false;
    auxiliaries.clear();
    main = null;
    selectFiles();
  });
  el('download-list').addEventListener('click', () => {
    if (!main || collision) return;
    // Preserve the manifest's integer type, including byte sizes above 2^53.
    const entries = files.map(({path,size,sha}) => '    {"path":' + JSON.stringify(path) +
      ',"size_bytes":' + BigInt(size).toString() + ',"sha256":' + JSON.stringify(sha || null) + '}');
    const json = '{\n  "schema_version":1,\n  "repo_id":' + JSON.stringify(selection.dataset.repo) +
      ',\n  "revision":' + JSON.stringify(selection.dataset.revision || null) +
      ',\n  "files":[\n' + entries.join(',\n') + '\n  ]\n}\n';
    const url = URL.createObjectURL(new Blob([json],{type:'application/json;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'gguf-file-list.json';
    document.body.append(link);
    try { link.click(); }
    finally { link.remove(); setTimeout(() => URL.revokeObjectURL(url),1000); }
  });
  function filter() {
    const query = el('search').value.trim().toLowerCase();
    const status = el('filter').value;
    let visible = 0;
    for (const {section, rows} of groups) {
      let count = 0;
      for (const row of rows) {
        const matches = row.querySelector('.name').textContent.toLowerCase().includes(query)
          && (!status || row.dataset.status === status);
        row.hidden = !matches;
        if (matches) count++;
      }
      section.hidden = count === 0;
      visible += count;
    }
    el('matches').textContent = visible === 0 ? 'No file sets match these filters.' :
      visible + (visible === 1 ? ' file set shown' : ' file sets shown');
  }
  function calculate() {
    const available = bytes(free, false), hold = bytes(reserve, true);
    const valid = available !== null && hold !== null;
    free.setAttribute('aria-invalid', available === null);
    reserve.setAttribute('aria-invalid', hold === null);
    if (available !== null) free.title = available.toLocaleString('en-US') + ' bytes';
    else free.removeAttribute('title');
    if (hold !== null) reserve.title = hold.toLocaleString('en-US') + ' bytes';
    else reserve.removeAttribute('title');
    el('budget-error').hidden = valid;
    const budget = valid ? available - hold : null;
    el('usable').textContent = valid ? quantity(budget > 0n ? budget : 0n) : '—';
    for (const {rows} of groups) for (const row of rows) {
      if (row.dataset.known !== '1') continue;
      const delta = valid ? budget - BigInt(row.dataset.size) : null;
      const status = !valid ? 'unset' : delta < 0n ? 'shortfall' : 'fits';
      row.dataset.status = status;
      row.querySelector('.badge').textContent = labels[status];
      row.querySelector('.delta').textContent = valid ?
        (delta < 0n ? quantity(-delta) + ' short' : quantity(delta) + ' left') : '';
    }
    filter();
    selectedBudget();
  }
  for (const field of [free,reserve]) {
    field.readOnly = false;
    field.addEventListener('input', calculate);
  }
  el('reset').hidden = false;
  el('reset').addEventListener('click', () => {
    free.value = free.defaultValue;
    reserve.value = reserve.defaultValue;
    calculate();
  });
  el('filters').hidden = false;
  el('search').addEventListener('input', filter);
  el('filter').addEventListener('change', filter);
  filter();
})();
""".strip()


_CSS = """
:root{color-scheme:light;--ink:#172e30;--muted:#476366;--line:#bed0ca;--paper:#fffef8;--teal:#075f53;font:16px/1.5 system-ui,sans-serif;background:#eaf0e9;color:var(--ink)}
*{box-sizing:border-box}[hidden]{display:none!important}body{max-width:66rem;margin:auto;padding:clamp(1rem,4vw,3rem)}
h1,h2,p{margin:0}h1{font-size:clamp(2rem,5vw,3.3rem);line-height:1.05;letter-spacing:-.045em}h2{font-size:1.25rem}
header{margin-bottom:1.3rem}.source{margin:.7rem 0 0;color:var(--muted);overflow-wrap:anywhere}.source bdi{font-family:ui-monospace,monospace}
section,.filters{background:var(--paper);border:1px solid var(--line);border-radius:12px;margin:0 0 1rem;padding:clamp(.9rem,3vw,1.6rem)}
.budget{background:#d9e9de}.budget-top,.section-title,.filters{display:flex;align-items:center;justify-content:space-between;gap:1rem}
.budget-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin:1rem 0}.budget label,.filters label{display:grid;gap:.3rem;font-size:.88rem}
.amount{display:flex;align-items:center;gap:.4rem;background:var(--paper);border:1px solid #849d95;border-radius:6px;padding:.45rem .6rem}
input,select,button{font:inherit;color:inherit}input{width:100%;min-width:0}.amount input{font-weight:650;padding:0;background:transparent;border:0}
.amount span,.budget p,.source,.filters output,small,.files-note{color:var(--muted)}
.capacity span,.capacity strong{display:block}.capacity span{font-size:.88rem}.capacity strong{font-size:1.35rem}
.budget p{font-size:.85rem}button{background:var(--paper);border:1px solid var(--line);border-radius:6px;padding:.35rem .7rem;cursor:pointer}
.filters{flex-wrap:wrap;justify-content:flex-start}.filters label:first-child{flex:1;min-width:min(14rem,100%)}
.filters input,.filters select{background:#fff;border:1px solid #849d95;border-radius:5px;padding:.45rem}
:focus-visible{outline:3px solid var(--teal);outline-offset:2px}.filters output{font-size:.84rem}.section-title span{font: .85rem ui-monospace,monospace}
.choice{margin-top:.55rem;border:1px solid var(--line);border-radius:7px}
summary{display:flex;align-items:center;justify-content:space-between;gap:1rem;cursor:pointer;padding:.75rem;list-style:none}summary::-webkit-details-marker{display:none}
summary::before{content:'▸';color:var(--teal)}details[open]>summary::before{content:'▾'}.identity{flex:1;min-width:0}
.name{overflow-wrap:anywhere;font:650 1rem/1.35 ui-monospace,monospace}.identity small,.decision small{display:block}
.decision{text-align:right}.badge{font-size:.8rem;font-weight:700;background:#eeebe3;padding:.2rem .55rem;border-radius:4px;display:inline-block}
[data-status=fits] .badge{color:#185842;background:#d3eddd}[data-status=shortfall] .badge{color:#75381e;background:#f9e2ca}
.file-list{border-top:1px solid var(--line);padding:.7rem}.warnings{color:#804322;padding-left:1.4rem}
.file-list a{color:var(--teal);text-underline-offset:.15em}
.picker{padding:.4rem 0 .65rem}.picker label{display:inline-flex;align-items:center;gap:.45rem;font-weight:650}
.pick-set{width:auto;accent-color:var(--teal)}.why-disabled{display:block;color:var(--muted);font-size:.85rem}
#selection-status{margin:.55rem 0}#selection-total{font-weight:700}#selected-paths{max-height:18rem;overflow:auto;overflow-wrap:anywhere}
#selected-paths h3{margin:.5rem 0 .1rem;font-size:.85rem}#selected-paths ul{margin:.2rem 0;padding-left:1.3rem;font:.8rem/1.5 ui-monospace,monospace}
#download-list{background:var(--teal);color:white;margin-top:.65rem}button:disabled{opacity:.55;cursor:default}
#verification label{display:grid;gap:.35rem;font-size:.9rem;font-weight:650}
.verify-inputs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(16rem,100%),1fr));gap:.8rem;margin:.85rem 0}
#verification input[type=file]{font:400 .85rem system-ui,sans-serif;max-width:100%}
#verify-status{overflow-wrap:anywhere;color:var(--muted)}#verify-status:not(:empty){margin:.6rem 0}
#verify-pages{display:flex;align-items:center;justify-content:flex-end;gap:.5rem;margin-top:.5rem}
#verify-results td:last-child{font:inherit;font-size:.84rem}
#verify-results tr:is([data-result=matched],[data-result=size-only]) td:last-child{color:#185842}
#verify-results tr:is([data-result=wrong-size],[data-result=wrong-digest],[data-result=missing],[data-result=ambiguous],[data-result=unreadable]) td:last-child{color:#75381e}
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap;border:0}
table{width:100%;border-collapse:collapse;table-layout:fixed}caption{text-align:left;font-weight:650}th,td{padding:.4rem .2rem;text-align:left;vertical-align:top;font-size:.88rem}
td{border-top:1px solid var(--line);overflow-wrap:anywhere;font-family:ui-monospace,monospace}th:last-child,td:last-child{text-align:right;width:clamp(6rem,27%,14rem)}
.files-note{font-size:.9rem;margin:.3rem 0}.warning{color:#65351f!important;margin:.5rem 0}
@media(max-width:560px){.budget-grid{grid-template-columns:1fr 1fr}.capacity{grid-column:1/-1}.amount{padding:.35rem}.filters output{width:100%}.decision{max-width:40%}}
""".strip()


def render_download_report(plan):
    """Return an offline HTML report. All inventory strings go into text nodes."""
    browser = Path(__file__).resolve().parent / "browser"
    worker = (browser / "download-verifier-worker.js").read_text(encoding="utf-8")
    interface = (browser / "download-verification.js").read_text(encoding="utf-8")
    worker_literal = json.dumps(worker).replace("<", r"\u003c")
    script = f"const DOWNLOAD_VERIFIER_WORKER = {worker_literal};\n{interface}\n{_SCRIPT}"
    script_hash = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    csp = ("default-src 'none'; base-uri 'none'; form-action 'none'; worker-src blob:; "
           f"style-src 'unsafe-inline'; script-src 'sha256-{script_hash}'")
    repo = escape(plan["repo_id"])
    revision = plan.get("revision")
    source = f'<bdi>{repo}</bdi>'
    pinned_url = None
    if revision:
        source += f' · <bdi>{escape(revision)}</bdi>'
        if (re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", plan["repo_id"], flags=re.ASCII)
                and all(part not in {".", ".."} for part in plan["repo_id"].split("/"))
                and re.fullmatch(r"[0-9a-fA-F]{40}", revision)):
            pinned_url = f'https://huggingface.co/{quote(plan["repo_id"], safe="/")}/blob/{revision}/'
    parts = []
    paths = sorted({file["path"] for item in plan["candidates"] + plan["auxiliary"] for file in item["files"]})
    path_order = {path: index for index, path in enumerate(paths)}
    for key, title in [("candidates", "Model file sets"), ("auxiliary", "Auxiliary file sets")]:
        sets = plan[key]
        if not sets:
            continue
        body = "".join(_choice(choice, pinned_url, plan, key == "candidates", path_order) for choice in sets)
        note = ('<p class="files-note">These files may be required by a model or runtime. '
                'Their sizes are evaluated separately.</p>' if key == "auxiliary" else "")
        parts.append(f'<section class="sets" id="{key}"><div class="section-title"><h2>{title}</h2>'
                     f'<span>{len(sets)}</span></div>{note}{body}</section>')
    if not plan["candidates"]:
        parts.insert(0, '<p class="files-note">No model file sets were found in this inventory.</p>')
    free = _field("Free disk space", "free-gib", plan["free_bytes"])
    reserve = _field("Space to keep free", "reserve-gib", plan["reserve_bytes"], reserve=True)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{csp}"><title>GGUF download planner</title><style>{_CSS}</style></head>
<body><main><header><h1>GGUF download planner</h1><p class="source">{source}</p></header>
<section class="budget" aria-labelledby="budget-heading"><div class="budget-top"><h2 id="budget-heading">Disk budget</h2>
<button type="button" id="reset" hidden>Reset budget</button></div><div class="budget-grid">{free}{reserve}
<div class="capacity"><span>Available after reserve</span><strong id="usable">{_quantity(plan["usable_bytes"])}</strong></div></div>
<p class="warning" id="budget-error" role="alert" hidden>Enter nonnegative decimal GiB amounts with up to nine decimal places, within 2⁶³−1 bytes.</p>
<p>Each set is compared with this budget individually. Runtime RAM and VRAM requirements are unknown.</p></section>
<section id="selection" hidden data-repo="{repo}" data-revision="{escape(revision or '')}" aria-labelledby="selection-heading">
<div class="budget-top"><h2 id="selection-heading">Your download</h2><button id="clear-selection" type="button" disabled>Clear selection</button></div>
<p id="selection-status" role="status">Open a model file set and choose it as the main model.</p>
<p id="selection-total" hidden></p><div id="selected-paths"></div>
<button id="download-list" type="button" disabled>Download file list</button>
</section>
<section id="verification" aria-labelledby="verify-heading" hidden>
<div class="section-title"><h2 id="verify-heading">Check downloaded files</h2><button id="verify-cancel" type="button" hidden>Cancel check</button></div>
<p class="files-note">Check files on this device against your selection. Choose individual files by name or the model folder containing the listed paths. Files with an expected SHA-256 are checked by content.</p>
<div class="verify-inputs"><label>Choose files<input id="verify-files" type="file" multiple></label>
<label id="verify-folder-label">Choose model folder<input id="verify-folder" type="file" webkitdirectory multiple></label></div>
<p id="verify-status" role="status"></p>
<div id="verify-results" hidden><table><thead><tr><th scope="col">Expected file</th><th scope="col">Check result</th></tr></thead><tbody id="verify-rows"></tbody></table>
<div id="verify-pages" hidden><button id="verify-prev" type="button">Previous</button><span id="verify-range" aria-live="polite"></span><button id="verify-next" type="button">Next</button></div></div>
</section>
<div class="filters" id="filters" hidden><label>Find a file set<input type="search" id="search" autocomplete="off" placeholder="Name or quantization"></label>
<label>Disk fit<select id="filter"><option value="">All verdicts</option><option value="fits">Fits</option>
<option value="shortfall">Short on disk</option><option value="unknown">Unknown</option></select></label><output id="matches" aria-live="polite"></output></div>
<div id="choices">{"".join(parts)}</div></main><script>{script}</script></body></html>
"""
