"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), drop: $("drop"), file: $("file"), inputPreview: $("inputPreview"), dropHint: $("dropHint"),
  paintWrap: $("paintWrap"), paint: $("paint"), paintBar: $("paintBar"), paintToggle: $("paintToggle"),
  paintTools: $("paintTools"), brush: $("brush"), paintUndo: $("paintUndo"), paintClear: $("paintClear"),
  changeImage: $("changeImage"), paintHint: $("paintHint"),
  refsRow: $("refsRow"), refs: $("refs"), refsHint: $("refsHint"), addRef: $("addRef"), refFile: $("refFile"),
  instructions: $("instructions"), keepRest: $("keepRest"), stepByStep: $("stepByStep"),
  presetRow: $("presetRow"), presetHint: $("presetHint"), run: $("run"), cancel: $("cancel"),
  model: $("model"), modelInfo: $("modelInfo"), realism: $("realism"), zoom: $("zoom"), quant: $("quant"), size: $("size"),
  steps: $("steps"), guidance: $("guidance"), seed: $("seed"), reuseSeed: $("reuseSeed"), randomSeed: $("randomSeed"),
  negWrap: $("negWrap"), negative: $("negative"), unload: $("unload"),
  view: $("view"), empty: $("empty"), progress: $("progress"), barFill: $("barFill"), progressText: $("progressText"),
  compareTag: $("compareTag"), meta: $("meta"), compare: $("compare"), useAsInput: $("useAsInput"),
  download: $("download"), notice: $("notice"), error: $("error"), history: $("history"),
};
const presetButtons = [...document.querySelectorAll(".seg button")];

const state = {
  info: null,
  input: null,        // {blob, url, width, height}
  refs: [],           // [{blob, url}]
  strokes: [],        // [{r, pts: [[x, y], ...]}] in 0..1 image coordinates; r relative to image width
  painting: false,
  preset: "best",
  jobId: null,
  current: null,      // history item shown in the viewer
};

const store = {
  get(k, d) { try { const v = localStorage.getItem("editor." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("editor." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

// ---------- server info ----------

function spec() {
  return state.info?.models.find((m) => m.key === els.model.value);
}

function presetDefaults(m) {
  const loaded = state.info?.loaded;
  const d = loaded && loaded.model === m.key && loaded.defaults ? loaded.defaults : m.defaults;
  return d[state.preset] || d.fast;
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
    els.keepRest.checked = store.get("keepRest", true);
    els.realism.checked = store.get("realism", true);
    els.zoom.checked = store.get("zoom", true);
    setPreset(store.get("preset", "best"));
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
    if (loaded.lora === false && m?.speedup_lora) modelText += " · speed-up LoRA failed, Fast runs 20 full steps";
  }
  els.status.innerHTML = `${gpuText}<br>${modelText}`;
}

function renderModel() {
  const m = spec();
  if (!m) return;
  // Models with a single setting run "fast"; going back to one with both restores the saved choice.
  if (!m.has_best && state.preset === "best") setPreset("fast", false);
  else if (m.has_best && state.preset !== store.get("preset", "best")) setPreset(store.get("preset", "best"), false);
  const d = presetDefaults(m);
  els.modelInfo.innerHTML = `${esc(m.description)}<br><b>License:</b> ${esc(m.license)} · <b>Download:</b> ${esc(m.download)} (first use)`;
  els.steps.placeholder = d.steps ? `auto (${d.steps})` : "auto";
  els.guidance.placeholder = `auto (${d.guidance})`;
  els.negWrap.hidden = !m.supports_negative;
  els.presetRow.hidden = !m.has_best;
  els.presetHint.textContent = state.preset === "best"
    ? `Full model, ${d.steps || "40"} steps. Most realistic; takes a few minutes per edit.`
    : `${d.steps}-step draft. Good for trying ideas, but less realistic: use Best for the final photo.`;
  els.refsRow.hidden = m.max_refs === 0;
  while (state.refs.length > m.max_refs) removeRef(state.refs.length - 1);
  els.addRef.disabled = state.refs.length >= m.max_refs;
}

function setPreset(name, save = true) {
  state.preset = name === "best" ? "best" : "fast";
  for (const b of presetButtons) b.setAttribute("aria-checked", String(b.dataset.preset === state.preset));
  if (save) store.set("preset", state.preset);
  if (state.info) renderModel();
}
for (const b of presetButtons) b.addEventListener("click", () => setPreset(b.dataset.preset));

// ---------- input photo & painting ----------

function setInput(blob) {
  if (!blob || !blob.type.startsWith("image/")) return showError("That file is not an image.");
  const url = URL.createObjectURL(blob);
  els.inputPreview.onload = () => {
    state.input = { blob, url, width: els.inputPreview.naturalWidth, height: els.inputPreview.naturalHeight };
    resizePaint();
  };
  els.inputPreview.src = url;
  state.input = { blob, url, width: 0, height: 0 };
  state.strokes = [];
  els.paintWrap.hidden = false;
  els.paintBar.hidden = false;
  els.dropHint.hidden = true;
  hideError();
  hideNotice();
  if (!state.current) showImage(url, false);
}

function setPainting(on) {
  state.painting = on;
  els.paintToggle.setAttribute("aria-pressed", String(on));
  els.paintToggle.textContent = on ? "Done painting" : (state.strokes.length ? "Edit painted area" : "Paint area to change");
  els.paintTools.hidden = !on;
  els.paintHint.hidden = !on && !state.strokes.length;
  els.paint.classList.toggle("active", on);
  els.drop.classList.toggle("painting", on);
}

function resizePaint() {
  const r = els.inputPreview.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  els.paint.width = Math.max(1, Math.round(r.width * dpr));
  els.paint.height = Math.max(1, Math.round(r.height * dpr));
  drawStrokes(els.paint.getContext("2d"), els.paint.width, els.paint.height, "rgba(255, 70, 90, 1)");
}

function drawStrokes(ctx, w, h, color) {
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineCap = ctx.lineJoin = "round";
  for (const s of state.strokes) {
    const lw = s.r * 2 * w;
    if (s.pts.length === 1) {
      ctx.beginPath();
      ctx.arc(s.pts[0][0] * w, s.pts[0][1] * h, lw / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    ctx.lineWidth = lw;
    ctx.beginPath();
    s.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
    ctx.stroke();
  }
}

function paintPoint(e) {
  const r = els.paint.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
}

els.paint.addEventListener("pointerdown", (e) => {
  if (!state.painting) return;
  e.preventDefault();
  e.stopPropagation();
  els.paint.setPointerCapture(e.pointerId);
  state.strokes.push({ r: Number(els.brush.value) / 100 / 2, pts: [paintPoint(e)] });
  resizePaint();
});
els.paint.addEventListener("pointermove", (e) => {
  if (!state.painting || !els.paint.hasPointerCapture(e.pointerId)) return;
  state.strokes[state.strokes.length - 1].pts.push(paintPoint(e));
  resizePaint();
});
els.paint.addEventListener("click", (e) => { if (state.painting) e.stopPropagation(); });
els.paintToggle.addEventListener("click", () => setPainting(!state.painting));
els.paintUndo.addEventListener("click", () => { state.strokes.pop(); resizePaint(); });
els.paintClear.addEventListener("click", () => { state.strokes = []; resizePaint(); });
els.changeImage.addEventListener("click", () => els.file.click());
window.addEventListener("resize", () => { if (state.input) resizePaint(); });

function maskBlob() {
  if (!state.strokes.length || !state.input?.width) return Promise.resolve(null);
  const scale = Math.min(1, 2048 / Math.max(state.input.width, state.input.height));
  const c = document.createElement("canvas");
  c.width = Math.round(state.input.width * scale);
  c.height = Math.round(state.input.height * scale);
  const ctx = c.getContext("2d");
  drawStrokes(ctx, c.width, c.height, "#fff");
  // White strokes on black: fill the background underneath what was drawn.
  ctx.globalCompositeOperation = "destination-over";
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, c.width, c.height);
  return new Promise((resolve) => c.toBlob(resolve, "image/png"));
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
    div.innerHTML = `<img alt="Extra image ${i + 2}" src="${r.url}"><span>image ${i + 2}</span><button type="button" title="Remove">×</button>`;
    div.querySelector("button").onclick = () => removeRef(i);
    return div;
  }));
  els.addRef.disabled = state.refs.length >= (spec()?.max_refs ?? 0);
  els.refsHint.hidden = state.refs.length === 0;
}

els.drop.addEventListener("click", () => { if (!state.painting) els.file.click(); });
els.drop.addEventListener("keydown", (e) => {
  if (!state.painting && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); els.file.click(); }
});
els.file.addEventListener("change", () => { if (els.file.files[0]) setInput(els.file.files[0]); els.file.value = ""; setPainting(false); });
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
  if (files[0]) { setInput(files[0]); setPainting(false); }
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
  setPainting(false);
});

// ---------- running edits ----------

async function run() {
  if (state.jobId) return;
  hideError();
  hideNotice();
  if (!state.input) return showError("Choose a photo to edit first.");
  const text = els.instructions.value.trim();
  if (!text) { els.instructions.focus(); return showError("Write what you want changed."); }
  if (state.painting) setPainting(false);

  const form = new FormData();
  form.append("image", state.input.blob, "image");
  state.refs.forEach((r, i) => form.append("refs", r.blob, `ref${i + 1}`));
  const mask = await maskBlob();
  if (mask) form.append("mask", mask, "mask.png");
  form.append("instructions", text);
  form.append("step_by_step", els.stepByStep.checked ? "true" : "false");
  form.append("keep_untouched", els.keepRest.checked ? "true" : "false");
  form.append("realism", els.realism.checked ? "true" : "false");
  form.append("zoom", els.zoom.checked ? "true" : "false");
  form.append("preset", spec()?.has_best ? state.preset : "fast");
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
    if (!res.ok) throw new Error(detailText(job.detail) || res.statusText);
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
    if (r.mode === "unchanged") {
      showNotice("The model did not visibly change the photo. Try rephrasing the instruction, a different seed, or Best quality.");
    }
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
  showProgress(label, job.fraction);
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
function showNotice(msg) { els.notice.textContent = msg; els.notice.hidden = false; }
function hideNotice() { els.notice.hidden = true; }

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
    els.meta.textContent = "Original photo";
    for (const b of [els.compare, els.useAsInput]) b.disabled = true;
    els.download.classList.add("disabled");
  }
}

function select(item) {
  state.current = item;
  showImage(item.url, true);
  const parts = [`${item.width}×${item.height}`];
  if (item.mode === "composited") parts.push(`${Math.max(0.1, item.changed * 100).toFixed(1)}% of the photo changed`);
  else if (item.mode === "full") parts.push("whole picture changed");
  if (item.zoom) parts.push(`close-up at ${item.zoom}× detail`);
  if (item.seed !== undefined && item.seed !== null) parts.push(`seed ${item.seed}`);
  if (item.seconds) parts.push(`${item.seconds} s`);
  if (item.instruction) parts.push(`“${item.instruction.length > 70 ? item.instruction.slice(0, 67) + "…" : item.instruction}”`);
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
  b.innerHTML = `<img loading="lazy" alt="" src="${item.thumb || item.url}">`;
  b.onclick = () => select(item);
  return b;
}

function addHistory(item) {
  els.history.prepend(thumb(item));
}

async function loadHistory() {
  try {
    const items = await (await fetch("/api/history")).json();
    els.history.replaceChildren(...items.map(thumb));
  } catch { /* not important */ }
}

// Hold to compare with the photo the result was made from.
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
  setPainting(false);
  els.instructions.focus();
  els.instructions.select();
});

// ---------- settings ----------

els.model.addEventListener("change", () => { store.set("model", els.model.value); renderModel(); });
els.quant.addEventListener("change", () => store.set("quant", els.quant.value));
els.size.addEventListener("change", () => store.set("size", els.size.value));
els.stepByStep.addEventListener("change", () => store.set("stepByStep", els.stepByStep.checked));
els.keepRest.addEventListener("change", () => store.set("keepRest", els.keepRest.checked));
els.realism.addEventListener("change", () => store.set("realism", els.realism.checked));
els.zoom.addEventListener("change", () => store.set("zoom", els.zoom.checked));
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
