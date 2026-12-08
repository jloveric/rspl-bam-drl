"use strict";

const byId = (id) => document.getElementById(id);
const canvas = byId("site-canvas");
const context = canvas.getContext("2d");
let baseScene;
let scene;
let dimensions;
let projection;
let drawing;
let runs = [];
let running = false;

async function request(url, body) {
  const response = await fetch(url, body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The server could not complete the request.");
  return data;
}

function status(id, message, error = false) {
  const element = byId(id);
  element.textContent = message;
  element.classList.toggle("error", error);
}

function rectangle(width, height) {
  return [[0, 0], [width, 0], [width, height], [0, height]];
}

function setScene(value, preset = "custom") {
  scene = structuredClone(value);
  byId("site-name").value = scene.name;
  byId("preset").value = preset;
  setDrawing(null);
}

function makePreset(name) {
  if (name === "default") {
    setScene(baseScene, name);
  } else if (name === "notch") {
    const {width, height} = dimensions;
    const notchX = Math.round(width * 0.75);
    const notchY = Math.round(height * 0.325);
    setScene({
      name: "L-shaped site", site: dimensions, obstacles: [], cutouts: [],
      boundary: [[0, 0], [notchX, 0], [notchX, notchY], [width, notchY], [width, height], [0, height]],
    }, name);
  }
}

function project([x, y]) {
  return [projection.left + x * projection.scale, projection.bottom - y * projection.scale];
}

function trace(points, close = true) {
  points.forEach((point, index) => {
    const [x, y] = project(point);
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  });
  if (close) context.closePath();
}

function fillPolygon(points, fill, stroke) {
  context.beginPath();
  trace(points);
  context.fillStyle = fill;
  context.fill();
  context.strokeStyle = stroke;
  context.stroke();
}

function renderSite() {
  if (!scene || canvas.clientWidth === 0) return;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  const {width: siteWidth, height: siteHeight} = dimensions;
  const scale = Math.min((width - 72) / siteWidth, (height - 65) / siteHeight);
  projection = {scale, left: (width - siteWidth * scale) / 2, bottom: (height + siteHeight * scale) / 2 - 2};
  const wholeSite = rectangle(siteWidth, siteHeight);
  const boundary = scene.boundary || wholeSite;
  fillPolygon(wholeSite, "#edf1e8", "#a2b4a6");
  fillPolygon(boundary, "#cfe1d1", "#32684e");
  for (const cutout of scene.cutouts) fillPolygon(cutout, "#f4f0e4", "#998563");
  for (const {x, y, width: w, depth: h} of scene.obstacles) {
    fillPolygon(
      [[x-w/2, y-h/2], [x+w/2, y-h/2], [x+w/2, y+h/2], [x-w/2, y+h/2]],
      "#899496", "#5e6f72",
    );
  }

  const largest = Math.max(siteWidth, siteHeight);
  const major = Math.max(5, Math.round(largest / 20) * 5);
  const minor = major / 5;
  context.font = '11px ui-monospace, monospace';
  context.fillStyle = "#50665a";
  context.strokeStyle = "rgba(62, 97, 79, .13)";
  context.lineWidth = 1;
  context.beginPath();
  for (let x = 0; x <= siteWidth; x += minor) {
    context.moveTo(...project([x, 0]));
    context.lineTo(...project([x, siteHeight]));
    if (x % major === 0) {
      context.textAlign = "center";
      const [labelX, labelY] = project([x, 0]);
      context.fillText(String(x), labelX, labelY + 17);
    }
  }
  for (let y = 0; y <= siteHeight; y += minor) {
    context.moveTo(...project([0, y]));
    context.lineTo(...project([siteWidth, y]));
    if (y % major === 0) {
      context.textAlign = "right";
      const [labelX, labelY] = project([0, y]);
      context.fillText(String(y), labelX - 7, labelY + 4);
    }
  }
  context.stroke();
  context.beginPath();
  trace(boundary);
  context.lineWidth = 2;
  context.strokeStyle = "#32684e";
  context.stroke();

  context.fillStyle = "#274b3e";
  context.textAlign = "center";
  context.fillText("N", width - 23, 22);
  context.beginPath();
  context.moveTo(width - 23, 28);
  context.lineTo(width - 28, 43);
  context.lineTo(width - 18, 43);
  context.closePath();
  context.fill();

  if (!drawing || drawing.points.length === 0) return;
  context.beginPath();
  trace(drawing.points, false);
  context.strokeStyle = "#995328";
  context.setLineDash([5, 4]);
  context.stroke();
  context.setLineDash([]);
  context.fillStyle = "#995328";
  for (const point of drawing.points) {
    const [x, y] = project(point);
    context.beginPath();
    context.arc(x, y, 4, 0, Math.PI * 2);
    context.fill();
  }
}

function setDrawing(kind) {
  drawing = kind ? {kind, points: []} : null;
  byId("drawing-controls").hidden = !drawing;
  byId("finish-draw").disabled = true;
  byId("undo").disabled = true;
  byId("generate-button").disabled = !!drawing || running;
  byId("draw-boundary").classList.toggle("selected", kind === "boundary");
  byId("draw-cutout").classList.toggle("selected", kind === "cutout");
  byId("clear-cutouts").hidden = !scene.cutouts.length;
  canvas.classList.toggle("drawing", !!drawing);
  renderSite();
}

function updatePoints() {
  byId("finish-draw").disabled = drawing.points.length < 3;
  byId("undo").disabled = drawing.points.length === 0;
  renderSite();
}

function finishDrawing() {
  const {points, kind} = drawing;
  if (kind === "boundary") scene.boundary = points;
  else scene.cutouts.push(points);
  byId("preset").value = "custom";
  setDrawing(null);
}

function switchView(results) {
  byId("generate-view").hidden = results;
  byId("results-view").hidden = !results;
  for (const [id, active] of [["generate-nav", !results], ["results-nav", results]]) {
    const button = byId(id);
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
  if (!results) renderSite();
}

function setLink(id, url) {
  const link = byId(id);
  link.hidden = !url;
  if (url) link.href = url;
  else link.removeAttribute("href");
}

function showLayout(layout) {
  const image = byId("layout-image");
  image.hidden = !layout;
  byId("empty-layout").hidden = !!layout;
  byId("layout-title").textContent = layout ? `Layout ${layout.rank} · ${layout.buildings} buildings` : "Layout preview";
  setLink("layout-download", layout?.image);
  if (layout) {
    image.src = layout.image;
    image.alt = `Site plan and sunlight analysis for layout ${layout.rank}`;
  } else {
    image.removeAttribute("src");
  }
  for (const button of byId("candidate-list").children) {
    button.setAttribute("aria-pressed", String(button.dataset.rank === String(layout?.rank)));
  }
}

function showRun(run) {
  const metrics = byId("run-metrics");
  metrics.replaceChildren();
  for (const [label, value] of [
    ["Valid candidates", `${run.valid} / ${run.count}`],
    ["Most buildings", run.best ?? "—"],
    ["Average buildings", run.mean?.toFixed(1) ?? "—"],
  ]) {
    const container = document.createElement("div");
    const strong = document.createElement("strong");
    const caption = document.createElement("span");
    strong.textContent = value;
    caption.textContent = label;
    container.append(strong, caption);
    metrics.append(container);
  }
  const candidates = byId("candidate-list");
  candidates.replaceChildren();
  for (const layout of run.layouts) {
    const button = document.createElement("button");
    button.className = "candidate";
    button.dataset.rank = layout.rank;
    const thumb = document.createElement("img");
    thumb.alt = "";
    thumb.src = layout.image;
    const caption = document.createElement("span");
    const label = document.createElement("strong");
    label.textContent = `Layout ${layout.rank} · ${layout.buildings} buildings`;
    const quality = document.createElement("small");
    quality.textContent = `Quality ${layout.quality.toFixed(3)}`;
    caption.append(label, quality);
    button.append(thumb, caption);
    button.addEventListener("click", () => showLayout(layout));
    candidates.append(button);
  }
  setLink("coordinate-download", run.coordinates);
  setLink("summary-download", run.summary);
  setLink("scene-download", run.scene);
  showLayout(run.layouts[0]);
}

async function openResults(selectedId) {
  switchView(true);
  status("results-status", "Loading results…");
  try {
    runs = await request("/api/runs");
    byId("results-content").hidden = runs.length === 0;
    status("results-status", runs.length ? "" : "Generate layouts to start your results library.");
    if (!runs.length) return;
    const select = byId("run-select");
    select.replaceChildren();
    for (const run of runs) {
      const date = new Date(run.created).toLocaleString([], {dateStyle: "medium", timeStyle: "short"});
      select.add(new Option(`${run.name} · ${date}`, run.id));
    }
    const chosen = runs.find((run) => run.id === selectedId) || runs[0];
    select.value = chosen.id;
    showRun(chosen);
  } catch (error) {
    status("results-status", error.message, true);
  }
}

async function importScene() {
  status("run-status", "");
  try {
    const imported = await request("/api/import", {yaml: byId("yaml-source").value});
    setScene(imported);
    byId("yaml-panel").open = false;
    status("run-status", "Scene imported.");
  } catch (error) {
    status("run-status", error.message, true);
  }
}

async function generate(event) {
  event.preventDefault();
  if (drawing || running) return;
  running = true;
  byId("generate-button").disabled = true;
  setLink("error-log", null);
  status("run-status", "Submitting scene…");
  try {
    const count = Number(byId("count").value);
    const seed = Number(byId("seed").value);
    const {id} = await request("/api/runs", {scene: {...scene, name: byId("site-name").value}, count, seed});
    while (true) {
      const run = await request(`/api/runs/${id}`);
      if (run.status === "complete") {
        status("run-status", `Generated ${run.valid} valid layouts.`);
        await openResults(id);
        break;
      }
      if (run.status === "failed") {
        setLink("error-log", run.log);
        throw new Error(run.error);
      }
      status("run-status", run.status === "queued" ? "Waiting for the GPU…" : `Generating ${count} candidates…`);
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  } catch (error) {
    status("run-status", error.message, true);
  } finally {
    running = false;
    byId("generate-button").disabled = !!drawing;
  }
}

byId("generate-nav").addEventListener("click", () => switchView(false));
byId("results-nav").addEventListener("click", () => openResults(byId("run-select").value));
byId("new-run").addEventListener("click", () => switchView(false));
byId("run-select").addEventListener("change", (event) => showRun(runs.find((run) => run.id === event.target.value)));
byId("preset").addEventListener("change", (event) => makePreset(event.target.value));
byId("draw-boundary").addEventListener("click", () => setDrawing("boundary"));
byId("draw-cutout").addEventListener("click", () => setDrawing("cutout"));
byId("clear-cutouts").addEventListener("click", () => { scene.cutouts = []; setDrawing(null); });
byId("cancel-draw").addEventListener("click", () => setDrawing(null));
byId("finish-draw").addEventListener("click", finishDrawing);
byId("undo").addEventListener("click", () => { drawing.points.pop(); updatePoints(); });
byId("apply-yaml").addEventListener("click", importScene);
byId("yaml-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (file) byId("yaml-source").value = await file.text();
});
byId("generate-form").addEventListener("submit", generate);
canvas.addEventListener("click", (event) => {
  if (!drawing || !projection) return;
  const bounds = canvas.getBoundingClientRect();
  const x = (event.clientX - bounds.left - projection.left) / projection.scale;
  const y = (projection.bottom - event.clientY + bounds.top) / projection.scale;
  if (x < -0.5 || y < -0.5 || x > dimensions.width + 0.5 || y > dimensions.height + 0.5) return;
  drawing.points.push([Math.round(x) || 0, Math.round(y) || 0]);
  updatePoints();
});
new ResizeObserver(renderSite).observe(canvas);

request("/api/settings").then((settings) => {
  baseScene = settings.scene;
  dimensions = settings.canvas;
  byId("canvas-size").textContent = `${dimensions.width} × ${dimensions.height} m model canvas`;
  byId("draw-boundary").disabled = false;
  byId("draw-cutout").disabled = false;
  makePreset("default");
}).catch((error) => status("run-status", error.message, true));
