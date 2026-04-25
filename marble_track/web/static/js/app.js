// Main app wiring: hooks up the footprint drawer, parameters form, generate
// button, log, file list, 3D viewer, and view-preset / toggle controls.

const $ = sel => document.querySelector(sel);
const $$ = sel => document.querySelectorAll(sel);
const MAX_MM = 28 * 25.4; // 711.2

function setStatus(text, kind = "") {
  const el = $("#status");
  el.textContent = text;
  el.className = "status " + kind;
}
function log(line) {
  const el = $("#log");
  el.textContent += line + "\n";
  el.scrollTop = el.scrollHeight;
}
function toast(msg) {
  let el = document.querySelector(".toast");
  if (el) el.remove();
  el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

function updateCanvasReadouts() {
  const d = window.footprintDrawer;
  if (!d) return;
  $("#coord-readout").textContent = d.cursor
    ? `cursor: ${d.cursor[0].toFixed(0)}, ${d.cursor[1].toFixed(0)} mm`
    : "cursor: —";
  const list = d.state().footprint;
  if (list.length < 2) {
    $("#bbox-readout").textContent = "bbox: —";
    $("#area-readout").textContent = "area: —";
  } else {
    const xs = list.map(v => v[0]), ys = list.map(v => v[1]);
    const w = Math.max(...xs) - Math.min(...xs);
    const h = Math.max(...ys) - Math.min(...ys);
    $("#bbox-readout").textContent = `bbox: ${w.toFixed(0)} × ${h.toFixed(0)} mm`;
    $("#area-readout").textContent = list.length >= 3
      ? `area: ${Math.round(polygonArea(list)).toLocaleString()} mm²`
      : "area: —";
    if (w > MAX_MM || h > MAX_MM) {
      toast(`Footprint too big — ${w.toFixed(0)} × ${h.toFixed(0)} exceeds CNC 711 mm.`);
    }
  }
}
function polygonArea(list) {
  let a = 0;
  for (let i = 0; i < list.length; i++) {
    const [x1, y1] = list[i];
    const [x2, y2] = list[(i + 1) % list.length];
    a += x1 * y2 - x2 * y1;
  }
  return Math.abs(a) / 2;
}

window.addEventListener("DOMContentLoaded", () => {
  const d = window.footprintDrawer;
  if (d) {
    d.onChange(updateCanvasReadouts);
    setInterval(updateCanvasReadouts, 80);
  }

  $$('input[name="draw-mode"]').forEach(r => {
    r.addEventListener("change", () => d && d.setMode(r.value));
  });
  $("#btn-close-poly").addEventListener("click", () => d && d.closeFootprint());
  $("#btn-undo").addEventListener("click", () => d && d.undoLast());
  $("#btn-clear-all").addEventListener("click", () => d && d.clearAll());
  $("#btn-load-demo").addEventListener("click", loadDemo);
  $("#btn-apply-paste").addEventListener("click", applyPaste);

  // Viewer buttons
  $("#btn-view-top").addEventListener("click", () => window.viewer?.frameView("top"));
  $("#btn-view-iso").addEventListener("click", () => window.viewer?.frameView("iso"));
  $("#btn-view-side").addEventListener("click", () => window.viewer?.frameView("side"));
  $("#btn-view-fit").addEventListener("click", () => window.viewer?.frameView("iso"));

  $("#tgl-posts").addEventListener("change", e => window.viewer?.setVisible("posts", e.target.checked));
  $("#tgl-rails").addEventListener("change", e => window.viewer?.setVisible("rails", e.target.checked));
  $("#tgl-ring").addEventListener("change", e => window.viewer?.setVisible("ring", e.target.checked));
  $("#tgl-base").addEventListener("change", e => window.viewer?.setVisible("base", e.target.checked));

  $("#btn-generate").addEventListener("click", onGenerate);
});

// ---- demo + paste --------------------------------------------------------

async function loadDemo() {
  const res = await fetch("/api/demo");
  const demo = await res.json();
  const d = window.footprintDrawer;
  d.clearAll();
  d.setFootprint(demo.footprint_vertices);
  // start/end are auto-detected by the backend — no longer in the demo payload.
  d.setStartPoint(null);
  d.setEndPoint(null);
  $("#ball-d").value = demo.ball_diameter_mm;
  $("#start-h").value = demo.start_height_mm;
  $("#end-h").value = demo.end_height_mm;
  if (demo.turns !== undefined) $("#turns").value = demo.turns;
  $("#seg-len").value = demo.segment_length_mm;
  const n = demo.footprint_vertices.length;
  setStatus(`demo loaded (${n} vertices)`, "ok");
  console.log(`Loaded demo with ${n} vertices`);
  log(`[demo] Loaded octagonal U with ${n} vertices`);
}

function applyPaste() {
  const text = $("#coord-paste").value;
  const verts = text.trim().split("\n")
    .map(line => line.replace(/[()\[\]]/g, "").split(",").map(s => parseFloat(s.trim())))
    .filter(p => p.length === 2 && !isNaN(p[0]) && !isNaN(p[1]));
  if (verts.length < 3) { toast("Paste: need at least 3 vertices"); return; }
  window.footprintDrawer.setFootprint(verts);
  setStatus("coordinates applied", "ok");
  log(`[paste] footprint: ${verts.length} vertices`);
}

// ---- generate ------------------------------------------------------------

async function onGenerate() {
  const d = window.footprintDrawer;
  const state = d.state();
  if (state.footprint.length < 3 || !state.footprintClosed) {
    toast("Close the footprint polygon first (double-click or press Enter)."); return;
  }
  if (!state.startPoint) { toast("Place the START marker on the canvas."); return; }
  if (!state.endPoint)   { toast("Place the END marker on the canvas.");   return; }

  const payload = {
    footprint_vertices: state.footprint,
    start_xy: state.startPoint,
    end_xy: state.endPoint,
    ball_diameter_mm: parseFloat($("#ball-d").value),
    start_height_mm: parseFloat($("#start-h").value),
    end_height_mm: parseFloat($("#end-h").value),
    turns: parseFloat($("#turns").value),
    segment_length_mm: parseFloat($("#seg-len").value),
    skip_stl: $("#skip-stl").checked,
  };

  const btn = $("#btn-generate");
  btn.disabled = true; btn.textContent = "Generating…";
  setStatus("running pipeline…", "busy");
  log(`[gen] footprint ${state.footprint.length}v, S=(${state.startPoint[0].toFixed(0)},${state.startPoint[1].toFixed(0)}), E=(${state.endPoint[0].toFixed(0)},${state.endPoint[1].toFixed(0)}), ball ${payload.ball_diameter_mm}mm, ${payload.turns} turns${payload.skip_stl ? ", skip-stl" : ""}`);

  try {
    const t0 = performance.now();
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
    if (!res.ok) {
      setStatus("error", "error");
      log(`[gen] FAILED: ${data.error || res.statusText}`);
      toast(data.error || "Generate failed");
      return;
    }
    log(`[gen] ok in ${elapsed}s (server: ${data.elapsed_s}s)`);
    setStatus("done", "ok");
    updateStats(data.preview.stats);
    updateFileList(data.files);
    window.viewer?.render(data.preview);
  } catch (e) {
    setStatus("error", "error");
    log(`[gen] EXCEPTION: ${e}`);
    toast(String(e));
  } finally {
    btn.disabled = false; btn.textContent = "Generate track";
  }
}

function updateStats(s) {
  $("#stats").innerHTML = `
    <div class="kv">
      <span>footprint bbox</span><span>${s.footprint_width_mm.toFixed(0)} × ${s.footprint_height_mm.toFixed(0)} mm</span>
      <span>path length</span><span>${s.length_mm.toFixed(0)} mm</span>
      <span>posts (on wood)</span><span>${s.n_posts}</span>
      <span>segments (max)</span><span>${s.n_segments} (${s.max_segment_mm.toFixed(1)} mm)</span>
      <span>z range</span><span>${s.start_z.toFixed(0)} → ${s.end_z.toFixed(0)} mm</span>
    </div>`;
}
function updateFileList(files) {
  const ul = $("#file-list");
  ul.innerHTML = "";
  if (!files || files.length === 0) {
    ul.innerHTML = '<li class="empty">No files yet.</li>'; return;
  }
  for (const f of files) {
    const li = document.createElement("li");
    li.innerHTML = `<a href="/api/download/${encodeURIComponent(f.name)}" target="_blank">${f.name}</a>
                    <span class="size">${(f.size / 1024).toFixed(1)} KB</span>`;
    ul.appendChild(li);
  }
}
