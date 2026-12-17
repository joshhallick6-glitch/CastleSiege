"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), drop: $("drop"), file: $("file"), inputPreview: $("inputPreview"), dropHint: $("dropHint"),
  refsRow: $("refsRow"), refs: $("refs"), addRef: $("addRef"), refFile: $("refFile"),
  instructions: $("instructions"), stepByStep: $("stepByStep"), run: $("run"), cancel: $("cancel"),
  model: $("model"), modelInfo: $("modelInfo"), quant: $("quant"), size: $("size"), steps: $("steps"),
  guidance: $("guidance"), seed: $("seed"), reuseSeed: $("reuseSeed"), randomSeed: $("randomSeed"),
  negWrap: $("negWrap"), negative: $("negative"), unload: $("unload"),
  view: $("view"), empty: $("empty"), progress: $("progress"), barFill: $("barFill"), progressText: $("progressText"),
  compareTag: $("compareTag"), meta: $("meta"), compare: $("compare"), useAsInput: $("useAsInput"),
  download: $("download"), error: $("error"), history: $("history"),
};

const state = {
  info: null,
  input: null,        // {blob, url}
  refs: [],           // [{blob, url}]
  jobId: null,
  current: null,      // history item shown in the viewer
  history: [],        // [{url, name, instruction, width, height, seed, seconds, source}]
};

const store = {
  get(k, d) { try { const v = localStorage.getItem("editor." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("editor." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

// ---------- server info ----------

function spec() {
  return state.info?.models.find((m) => m.key === els.model.value);
}

function effectiveDefaults(m) {
  const loaded = state.info?.loaded;
  return loaded && loaded.model === m.key && loaded.defaults ? loaded.defaults : m.defaults;
}

async function loadInfo() {
  const res = await fetch("/api/info");
  state.info = await res.json();
  const info = state.info;

  if (!els.model.options.length) {
    for (const m of info.models) els.model.add(new Option(m.label, m.key));
    for (const [k, label] of Object.entries(info.quant_modes)) els.quant.add(new Option(label, k));
    const savedModel = store.get("model", info.default_model);
    els.model.value = info.models.some((m) => m.key === savedModel) ? savedModel : info.default_model;
    els.quant.value = store.get("quant", "auto");
    els.size.value = store.get("size", "1");
    els.stepByStep.checked = store.get("stepByStep", false);
  }
  renderStatus();
  renderModel();
}

function renderStatus() {
  const { gpu, loaded, demo, models } = state.info;
  const gpuText = demo ? "<b>Demo mode</b> · no GPU used" : `<b>${esc(gpu.name)}</b> · ${gpu.total_gb} GB`;
  let modelText = "no model loaded yet (loads on the first edit)";
  if (loaded?.model) {
    const m = models.find((x) => x.key === loaded.model);
    const quant = { nf4: "4-bit", int8: "8-bit", bf16: "full precision" }[loaded.quant] || loaded.quant;
    const place = { gpu: "all on GPU", model: "swapping parts to RAM", group: "streaming from RAM", demo: "demo" }[loaded.placement] || loaded.placement;
    modelText = `<b>${esc(m ? m.label : loaded.model)}</b> loaded · ${quant} · ${place}`;
    if (loaded.lora === false && m?.speedup_lora) modelText += " · speed-up LoRA failed, using full steps";
  }
  els.status.innerHTML = `${gpuText}<br>${modelText}`;
}

function renderModel() {
  const m = spec();
  if (!m) return;
  const d = effectiveDefaults(m);
  els.modelInfo.innerHTML = `${esc(m.description)}<br><b>License:</b> ${esc(m.license)} · <b>Download:</b> ${esc(m.download)} (first use)`;
  els.steps.placeholder = d.steps ? `auto (${d.steps})` : "auto";
  els.guidance.placeholder = `auto (${d.guidance})`;
  els.negWrap.hidden = !m.supports_negative;
  els.refsRow.hidden = m.max_refs === 0;
  while (state.refs.length > m.max_refs) removeRef(state.refs.length - 1);
  els.addRef.disabled = state.refs.length >= m.max_refs;
}

// ---------- input images ----------

function setInput(blob) {
  if (!blob || !blob.type.startsWith("image/")) return showError("That file is not an image.");
  state.input = { blob, url: URL.createObjectURL(blob) };
  els.inputPreview.src = state.input.url;
  els.inputPreview.hidden = false;
  els.dropHint.hidden = true;
  hideError();
  if (!state.current) showImage(state.input.url, false);
}

function addRef(blob) {
  const m = spec();
  if (!blob.type.startsWith("image/") || state.refs.length >= (m?.max_refs ?? 0)) return;
  state.refs.push({ blob, url: URL.createObjectURL(blob) });
  renderRefs();
}

function removeRef(i) {
  URL.revokeObjectURL(state.refs[i].url);
  state.refs.splice(i, 1);
  renderRefs();
}

function renderRefs() {
  els.refs.replaceChildren(...state.refs.map((r, i) => {
    const div = document.createElement("div");
    div.className = "ref";
    div.innerHTML = `<img alt="Reference image ${i + 2}" src="${r.url}"><span>image ${i + 2}</span><button type="button" title="Remove">×</button>`;
    div.querySelector("button").onclick = () => removeRef(i);
    return div;
  }));
  els.addRef.disabled = state.refs.length >= (spec()?.max_refs ?? 0);
  $("refsHint").hidden = state.refs.length === 0;
}

els.drop.addEventListener("click", () => els.file.click());
els.drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.file.click(); } });
els.file.addEventListener("change", () => { if (els.file.files[0]) setInput(els.file.files[0]); els.file.value = ""; });
els.addRef.addEventListener("click", () => els.refFile.click());
els.refFile.addEventListener("change", () => { for (const f of els.refFile.files) addRef(f); els.refFile.value = ""; });

for (const ev of ["dragenter", "dragover"]) {
  els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.add("over"); });
}
for (const ev of ["dragleave", "drop"]) {
  els.drop.addEventListener(ev, (e) => { e.preventDefault(); els.drop.classList.remove("over"); });
}
els.drop.addEventListener("drop", (e) => {
  const files = [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"));
  if (files[0]) setInput(files[0]);
  for (const f of files.slice(1)) addRef(f);
});
// Dropping elsewhere on the page should not navigate away.
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (!item) return;
  e.preventDefault();
  setInput(item.getAsFile());
});

// ---------- running edits ----------

async function run() {
  if (state.jobId) return;
  hideError();
  if (!state.input) return showError("Choose an image to edit first.");
  const text = els.instructions.value.trim();
  if (!text) { els.instructions.focus(); return showError("Write what you want changed."); }

  const form = new FormData();
  form.append("image", state.input.blob, "image");
  state.refs.forEach((r, i) => form.append("refs", r.blob, `ref${i + 1}`));
  form.append("instructions", text);
  form.append("step_by_step", els.stepByStep.checked ? "true" : "false");
  form.append("model", els.model.value);
  form.append("quant", els.quant.value);
  form.append("megapixels", els.size.value);
  form.append("steps", els.steps.value);
  form.append("guidance", els.guidance.value);
  form.append("seed", els.seed.value);
  form.append("negative_prompt", els.negative.value);

  setBusy(true);
  showProgress("Sending…", null);
  let job;
  try {
    const res = await fetch("/api/jobs", { method: "POST", body: form });
    job = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(detailText(job.detail) || res.statusText);
  } catch (err) {
    setBusy(false);
    hideProgress();
    return showError(String(err.message || err));
  }
  state.jobId = job.id;
  poll(job.id, state.input.url, 0);
}

async function poll(id, sourceUrl, seen) {
  let job;
  try {
    const res = await fetch(`/api/jobs/${id}`);
    job = await res.json();
    if (!res.ok) throw new Error(job.detail || res.statusText);
  } catch (err) {
    // The server may be busy loading a model; keep trying.
    showProgress(`Waiting for the server… (${err.message || err})`, null);
    setTimeout(() => poll(id, sourceUrl, seen), 2000);
    return;
  }

  // Show results as they arrive (step-by-step mode produces several).
  for (const r of job.results.slice(seen)) {
    const item = { ...r, source: sourceUrl };
    sourceUrl = r.url;
    addHistory(item);
    select(item);
  }
  seen = job.results.length;

  if (["done", "error", "cancelled"].includes(job.state)) {
    state.jobId = null;
    setBusy(false);
    hideProgress();
    if (job.state === "error") showError(job.error || "The edit failed.");
    loadInfo().catch(() => {});
    return;
  }
  const label = job.state === "queued" ? "Waiting for the GPU…" : job.message;
  showProgress(label, job.state === "running" || job.fraction !== null ? job.fraction : null);
  setTimeout(() => poll(id, sourceUrl, seen), job.state === "running" ? 400 : 800);
}

async function cancel() {
  if (!state.jobId) return;
  els.cancel.disabled = true;
  await fetch(`/api/jobs/${state.jobId}/cancel`, { method: "POST" }).catch(() => {});
}

function setBusy(busy) {
  els.run.disabled = busy;
  els.cancel.hidden = !busy;
  els.cancel.disabled = false;
  els.unload.disabled = busy;
}

function showProgress(text, fraction) {
  els.progress.hidden = false;
  els.progressText.textContent = text;
  const bar = els.barFill.parentElement;
  if (fraction === null || fraction === undefined) {
    bar.classList.add("indeterminate");
    els.barFill.style.width = "";
  } else {
    bar.classList.remove("indeterminate");
    els.barFill.style.width = `${Math.round(fraction * 100)}%`;
  }
}

function hideProgress() { els.progress.hidden = true; }

function showError(msg) { els.error.textContent = msg; els.error.hidden = false; }
function hideError() { els.error.hidden = true; }

els.run.addEventListener("click", run);
els.cancel.addEventListener("click", cancel);
els.instructions.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
});

// ---------- viewer & history ----------

function showImage(url, isResult) {
  els.view.src = url;
  els.view.hidden = false;
  els.empty.hidden = true;
  if (!isResult) {
    els.meta.textContent = "Original image";
    for (const b of [els.compare, els.useAsInput]) b.disabled = true;
    els.download.classList.add("disabled");
  }
}

function select(item) {
  state.current = item;
  showImage(item.url, true);
  const parts = [`${item.width}×${item.height}`];
  if (item.seed !== undefined && item.seed !== null) parts.push(`seed ${item.seed}`);
  if (item.seconds) parts.push(`${item.seconds} s`);
  if (item.instruction) parts.push(`“${item.instruction.length > 80 ? item.instruction.slice(0, 77) + "…" : item.instruction}”`);
  els.meta.textContent = parts.join(" · ");
  els.compare.disabled = !item.source;
  els.useAsInput.disabled = false;
  els.download.href = item.url;
  els.download.download = item.name || "edited.png";
  els.download.classList.remove("disabled");
  for (const t of els.history.children) t.classList.toggle("active", t.dataset.url === item.url);
}

function thumb(item) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "thumb";
  b.dataset.url = item.url;
  b.title = item.instruction || item.name;
  b.innerHTML = `<img loading="lazy" alt="" src="${item.url}">`;
  b.onclick = () => select(item);
  return b;
}

function addHistory(item) {
  state.history.unshift(item);
  els.history.prepend(thumb(item));
}

async function loadHistory() {
  try {
    const items = await (await fetch("/api/history")).json();
    state.history = items;
    els.history.replaceChildren(...items.map(thumb));
  } catch { /* not important */ }
}

// Hold to compare with the image the result was made from.
function compareOn(e) {
  if (!state.current?.source) return;
  e.preventDefault();
  els.view.src = state.current.source;
  els.compareTag.hidden = false;
}
function compareOff() {
  if (!state.current || els.compareTag.hidden) return;
  els.view.src = state.current.url;
  els.compareTag.hidden = true;
}
els.compare.addEventListener("pointerdown", compareOn);
els.view.addEventListener("pointerdown", compareOn);
for (const ev of ["pointerup", "pointerleave", "pointercancel", "blur"]) {
  els.compare.addEventListener(ev, compareOff);
  els.view.addEventListener(ev, compareOff);
}
window.addEventListener("pointerup", compareOff);

els.useAsInput.addEventListener("click", async () => {
  if (!state.current) return;
  const blob = await (await fetch(state.current.url)).blob();
  setInput(blob);
  els.instructions.focus();
  els.instructions.select();
});

// ---------- settings ----------

els.model.addEventListener("change", () => { store.set("model", els.model.value); renderModel(); });
els.quant.addEventListener("change", () => store.set("quant", els.quant.value));
els.size.addEventListener("change", () => store.set("size", els.size.value));
els.stepByStep.addEventListener("change", () => store.set("stepByStep", els.stepByStep.checked));
els.reuseSeed.addEventListener("click", () => { if (state.current?.seed != null) els.seed.value = state.current.seed; });
els.randomSeed.addEventListener("click", () => { els.seed.value = ""; });
els.unload.addEventListener("click", async () => {
  els.unload.disabled = true;
  try {
    const job = await (await fetch("/api/unload", { method: "POST" })).json();
    for (let i = 0; i < 50; i++) {
      const j = await (await fetch(`/api/jobs/${job.id}`)).json();
      if (j.state === "done" || j.state === "error") break;
      await new Promise((r) => setTimeout(r, 300));
    }
    await loadInfo();
  } finally {
    els.unload.disabled = false;
  }
});

function detailText(d) {
  if (Array.isArray(d)) return d.map((x) => `${(x.loc || []).slice(-1)[0] || ""}: ${x.msg}`).join("; ");
  return d ? String(d) : "";
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

loadInfo().catch((e) => { els.status.textContent = "Cannot reach the server: " + e; });
loadHistory();
