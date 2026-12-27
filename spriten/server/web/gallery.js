"use strict";

const TYPES = [
  ["sprite", "Sprites"], ["animation", "Animations"], ["effect", "Effects"], ["elements", "Effect elements"],
  ["tiles", "Tiles"], ["map", "Maps"], ["background", "Backgrounds"], ["sound", "Sounds"], ["music", "Music"],
];
const $ = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)");
const state = { projects: [], project: null, data: null, filter: "all", search: "" };
const cards = new Map(); // "type/id" -> { json, node }, so a refresh does not interrupt playing sounds
const sections = new Map(TYPES.map(([type, label]) => [type, el("section", { className: `group ${type}` }, el("h2", {}, label), el("div", { className: "grid" }))]));

/** Make an element. Text is always set as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== "list") node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const message = $("message"); // moves between the page and an open dialog
let messageTimer;
function say(text) {
  clearTimeout(messageTimer);
  message.textContent = text;
  // A modal dialog covers the page, so the message has to be inside it.
  (document.querySelector("dialog[open]") ?? document.body).append(message);
  messageTimer = setTimeout(() => (message.textContent = ""), 6000);
}

async function api(path, method = "GET", body) {
  const response = await fetch(path, {
    method,
    headers: body ? { "content-type": "application/json" } : {},
    body: body && JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.message || `The server answered with an error (${response.status}).`);
  return data;
}

/** Run a change, show a problem if there is one, then refresh. */
async function change(work, done) {
  try {
    await work();
    if (done) say(done);
    return true;
  } catch (error) {
    say(error.message);
    return false;
  } finally {
    await refresh();
  }
}

function confirmDelete(title, text) {
  $("confirm-title").textContent = title;
  $("confirm-text").textContent = text;
  const dialog = $("confirm");
  dialog.returnValue = "no";
  dialog.showModal();
  return new Promise((resolve) => dialog.addEventListener("close", () => resolve(dialog.returnValue === "yes"), { once: true }));
}

/** Play an asset's frames in `img` until stopped. Returns the stop function. */
function play(img, item) {
  if (!item.fps || item.images.length < 2 || still.matches) return () => {};
  item.images.forEach((frame) => (new Image().src = frame.url));
  let index = 0;
  const timer = setInterval(() => {
    if (!img.isConnected) return clearInterval(timer);
    img.src = item.images[index++ % item.images.length].url;
  }, 1000 / item.fps);
  return () => clearInterval(timer);
}

const describe = (item) => item.details.join(" · ");
const slug = (text) => text.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");

/** A link that saves `file` under a name made of the asset's title and `part`. */
function download(item, file, part = file.label, text = file.label) {
  const name = [slug(item.title).slice(0, 50) || item.type, slug(part)].filter(Boolean).join("-");
  return el("a", { className: "button", href: file.url, download: `${name}.${file.url.split(".").pop()}`, title: file.path }, text);
}

function takes(item, withFiles) {
  return el("div", { className: "takes" }, ...item.audio.map((take) =>
    el("div", { className: "take" },
      el("small", {}, `${take.label} · ${take.seconds < 10 ? take.seconds.toFixed(1) : Math.round(take.seconds)} s`),
      el("audio", { controls: true, preload: "none", loop: take.loop, src: take.url, "aria-label": `${item.title}, ${take.label}` }),
      withFiles && el("div", { className: "actions" }, ...take.files.map((file) => download(item, file, item.audio.length > 1 ? take.label : ""))),
    )));
}

function card(item) {
  const image = item.cover && el("img", { className: "art", src: item.cover, alt: "", loading: "lazy" });
  let stop = () => {};
  const start = () => { stop(); if (image) stop = play(image, item); };
  const end = () => { stop(); if (image) image.src = item.cover; };
  return el("article", { className: `card ${item.audio.length ? "audio" : ""}` },
    el("button", { className: "open", onclick: () => openItem(item), onmouseenter: start, onmouseleave: end, onfocus: start, onblur: end },
      el("span", { className: "cover checks" }, image),
      el("span", { className: "about" },
        el("strong", {}, item.title),
        el("small", {}, describe(item)),
        item.error && el("span", { className: "error" }, `Partly finished: ${item.error}`))),
    item.audio.length ? takes(item, false) : null);
}

function visible() {
  const words = state.search.toLowerCase().split(/\s+/).filter(Boolean);
  return state.data.items.filter((item) => {
    const text = `${item.title} ${item.prompt} ${describe(item)}`.toLowerCase();
    return (state.filter === "all" || item.type === state.filter) && words.every((word) => text.includes(word));
  });
}

/** Show exactly `nodes`. Moving a node stops its sound, so this touches only what changed. */
function place(parent, nodes) {
  for (const child of [...parent.children]) if (!nodes.includes(child)) child.remove();
  nodes.forEach((node, i) => { if (parent.children[i] !== node) parent.insertBefore(node, parent.children[i] ?? null); });
}

function drawGrid() {
  const shown = visible();
  const keep = new Set();
  const nodes = {};
  for (const item of shown) {
    const key = `${item.type}/${item.id}`, json = JSON.stringify(item);
    keep.add(key);
    if (cards.get(key)?.json !== json) cards.set(key, { json, node: card(item) });
    (nodes[item.type] ??= []).push(cards.get(key).node);
  }
  for (const key of cards.keys()) if (!keep.has(key)) cards.delete(key);
  for (const [type, section] of sections) place(section.lastChild, nodes[type] ?? []);
  place($("groups"), [...sections].filter(([type]) => nodes[type]).map(([, section]) => section));
  $("empty").hidden = shown.length > 0;
  $("empty").textContent = state.data.items.length ? "Nothing matches." : "Nothing here yet. Ask your agent to make something for this project.";
}

function drawFilters() {
  const counts = Object.groupBy(state.data.items, (item) => item.type);
  if (state.filter !== "all" && !counts[state.filter]) state.filter = "all";
  const chip = (type, label, count) =>
    el("button", { "aria-pressed": String(state.filter === type), onclick: () => { state.filter = type; draw(); } }, `${label} ${count}`);
  $("filters").replaceChildren(
    chip("all", "All", state.data.items.length),
    ...TYPES.filter(([type]) => counts[type]).map(([type, label]) => chip(type, label, counts[type].length)));
}

function drawJobs() {
  const jobs = state.data.jobs;
  $("jobs").hidden = !jobs.length;
  $("jobs").replaceChildren(...jobs.map((job) => {
    const active = job.status === "running" || job.status === "queued";
    const id = encodeURIComponent(job.generationId);
    return el("div", { className: `job ${job.status}` },
      el("div", { className: "what" },
        el("strong", {}, job.prompt || job.kind), " ",
        el("small", {}, `${job.kind} · ${job.status === "running" ? job.stage : job.status}`),
        job.error && el("div", { className: "error" }, job.error)),
      job.status === "running" && el("progress", { value: job.progress, max: 1, "aria-label": "Progress" }),
      job.status === "queued" && el("button", { onclick: () => change(() => api(`/v1/generations/${id}/cancel`, "POST"), "Cancelled.") }, "Cancel"),
      !active && el("button", { onclick: () => change(() => api(`/v1/generations/${id}`, "DELETE")) }, "Dismiss"));
  }));
}

function drawStyle() {
  const { palette, images } = state.data.style;
  $("style").hidden = !palette.length && !images.length;
  $("style").replaceChildren(
    el("div", { className: "palette", role: "img", "aria-label": `Palette of ${palette.length} colors` },
      ...palette.map((color) => {
        const swatch = el("span", { title: color });
        swatch.style.background = color;
        return swatch;
      })),
    el("div", { className: "swatches" }, ...images.map((image) =>
      el("a", { href: image.url, target: "_blank", title: image.label }, el("img", { src: image.url, alt: image.label })))));
}

function draw() {
  drawStyle();
  drawJobs();
  drawFilters();
  drawGrid();
}

function openItem(item) {
  document.querySelectorAll("audio").forEach((audio) => audio.pause());
  const dialog = $("detail");
  let shown = item.images.find((image) => image.selected) ?? item.images[0];
  let stop = () => {};
  const image = shown && el("img", { className: "art", src: item.fps ? item.cover : shown.url, alt: item.title });
  const chosen = el("div", { className: "actions" });
  const strip = el("div", { className: "strip" });

  function drawChosen() {
    chosen.replaceChildren(...[
      shown && download(item, shown, shown.label, `Download ${shown.label.toLowerCase()}`),
      shown && el("button", { onclick: () => copy(shown.path) }, "Copy file path"),
      shown?.variantId && !shown.selected && el("button", { onclick: useVariant }, "Use this variant"),
    ].filter(Boolean));
    strip.replaceChildren(...(item.images.length > 1 ? item.images : []).map((picture) =>
      el("button", { "aria-pressed": String(picture === shown), onclick: () => { stop(); shown = picture; image.src = picture.url; drawChosen(); } },
        el("img", { className: "art checks", src: picture.url, alt: "", loading: "lazy" }),
        picture.selected ? `${picture.label} ✓` : picture.label)));
  }

  async function useVariant() {
    const variantId = shown.variantId;
    if (await change(() => api("/v1/generations/select", "POST", { spriteId: item.id, variantId }), "Variant selected.")) {
      const fresh = state.data.items.find((other) => other.type === item.type && other.id === item.id);
      if (fresh) openItem(fresh);
    }
  }

  async function remove() {
    const animations = item.type === "sprite" ? " Animations made from it are deleted too." : "";
    if (!(await confirmDelete(`Delete “${item.title.slice(0, 80)}”?`, `The files are removed from your disk. This cannot be undone.${animations}`))) return;
    if (await change(() => api(`/v1/assets/${item.type}/${encodeURIComponent(item.id)}`, "DELETE"), "Deleted.")) dialog.close();
  }

  drawChosen();
  document.body.append(message); // out of the content that is replaced now
  dialog.replaceChildren(el("div", { className: "sheet" },
    el("div", { className: "top" },
      el("div", {},
        el("h2", { id: "detail-title" }, item.title),
        item.prompt !== item.title && el("p", {}, item.prompt),
        el("small", {}, `${describe(item)} · ${new Date(item.createdAt).toLocaleString()}`)),
      el("button", { onclick: () => dialog.close(), autofocus: true }, "Close")),
    item.error && el("p", { className: "error" }, `Partly finished: ${item.error}`),
    image && el("div", { className: "stage checks" }, image),
    item.images.length ? strip : null,
    item.images.length ? chosen : null,
    item.audio.length ? takes(item, true) : null,
    el("div", { className: "actions" },
      ...item.files.map((file) => download(item, file)),
      el("button", { onclick: () => copy(item.folder) }, "Copy folder path"),
      el("button", { className: "danger", onclick: remove }, "Delete…"))));
  if (!dialog.open) dialog.showModal();
  if (message.textContent) dialog.append(message);
  if (image) stop = play(image, item);
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    say("Copied.");
  } catch {
    say(text); // the clipboard works only at localhost or over HTTPS
  }
}

/** While another project loads, the old one's content is still there: nothing in it may be used. */
function lock(on) {
  document.querySelector("main").inert = on;
  $("delete-project").disabled = on;
}

const madeAt = (project) => new Date(project.createdAt).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

let timer, asked = 0;
async function refresh() {
  clearTimeout(timer);
  const turn = ++asked;
  const wanted = decodeURIComponent(location.hash.slice(1)) || state.project;
  if (wanted !== state.project) lock(true);
  try {
    const { projects } = await api("/v1/projects");
    const project = projects.find((p) => p.id === wanted) ?? projects[0];
    const data = project && (await api(`/v1/projects/${encodeURIComponent(project.id)}/gallery`));
    if (turn !== asked) return; // a newer refresh is on its way
    const switched = state.project !== project?.id;
    Object.assign(state, { projects, project: project?.id, data });
    if (switched) cards.clear();
    const list = JSON.stringify(projects.map((p) => [p.id, p.name]));
    if ($("project").dataset.list !== list) {
      $("project").dataset.list = list;
      const twin = (p) => projects.some((other) => other !== p && other.name === p.name);
      $("project").replaceChildren(...projects.map((p) => el("option", { value: p.id }, twin(p) ? `${p.name} · ${madeAt(p)}` : p.name)));
    }
    $("project").value = project?.id ?? "";
    if (project && project.id !== wanted) history.replaceState(null, "", `#${encodeURIComponent(project.id)}`);
    $("delete-project").hidden = !project;
    if (data) draw();
    else {
      for (const id of ["style", "jobs", "filters", "groups"]) $(id).replaceChildren();
      $("empty").hidden = false;
      $("empty").textContent = "No projects yet. Ask your agent to create one.";
    }
    lock(false);
    if (message.dataset.lost) { delete message.dataset.lost; message.textContent = ""; }
  } catch (error) {
    if (turn !== asked) return;
    say(error instanceof TypeError ? "Spriten is not running. Start it with “spriten serve”." : error.message);
    message.dataset.lost = "1";
  }
  const busy = state.data?.jobs.some((job) => job.status === "running" || job.status === "queued");
  timer = setTimeout(refresh, busy ? 2000 : 10000);
}

$("project").addEventListener("change", (event) => {
  lock(true);
  location.hash = encodeURIComponent(event.target.value);
  refresh();
});
$("search").addEventListener("input", (event) => { state.search = event.target.value; if (state.data) drawGrid(); });
$("delete-project").addEventListener("click", async () => {
  const { project, items } = state.data;
  if ($("project").value !== project.id) return; // never delete another project than the one named above
  const count = items.length === 1 ? "1 asset" : `${items.length} assets`;
  if (!(await confirmDelete(`Delete the project “${project.name}”?`, `Created ${madeAt(project)} (${project.id}). Its style and ${count} are removed from your disk. This cannot be undone.`))) return;
  await change(async () => {
    await api(`/v1/projects/${encodeURIComponent(project.id)}`, "DELETE");
    history.replaceState(null, "", location.pathname);
    state.project = null;
  }, "Project deleted.");
});
$("detail").addEventListener("click", (event) => { if (event.target === $("detail")) $("detail").close(); });
$("detail").addEventListener("close", () => { $("detail").querySelectorAll("audio").forEach((audio) => audio.pause()); document.body.append(message); });
// Play one sound at a time.
document.addEventListener("play", (event) => {
  document.querySelectorAll("audio").forEach((audio) => { if (audio !== event.target) audio.pause(); });
}, true);
addEventListener("hashchange", refresh);
document.addEventListener("visibilitychange", () => (document.hidden ? clearTimeout(timer) : refresh()));
refresh();
