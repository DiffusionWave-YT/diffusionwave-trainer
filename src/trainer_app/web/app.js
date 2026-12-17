"use strict";
const $ = (s) => document.querySelector(s);
const app = $("#app"),
  dialog = $("#dialog");
let invite = /^#dw=([\w-]+)$/.exec(location.hash)?.[1] || "";
let token = "", opening = null, connectionError = "";
const legacySession = "dw:" + location.pathname;
if (!invite) token = location.hash ? decodeURIComponent(location.hash.slice(1)) : sessionStorage.getItem(legacySession) || "";
if (location.hash) history.replaceState(null, "", location.pathname + location.search);
let lang = localStorage.getItem("dw_language") || "es";
let modelId = "";
const h3 = () => modelId === "minimax_h3";
const k2 = () => modelId === "krea2";
const projectionSets = () => [boot.projections, boot.projections.slice(0, k2() ? 5 : 2), boot.projections.slice(k2() ? 5 : 2)];
const fileCountLabel = () => cfg.full ? t("Modelos previstos", "Planned models") : t("LoRA previstos");
const vramLabel = () => k2() ? t("VRAM base total", "Total base VRAM") : t("VRAM base");
const datasetJob = (job) => job === "review" || (h3() && job === "audio");
const blockCount = () => h3() ? 50 : k2() ? 28 : 34;
const speedUnit = () => h3() ? "clips/s" : "img/s";
let boot,
  cfg,
  info = {},
  state = {},
  profile = "",
  dirty = false,
  modelsOK = false,
  configured = false;
let page = -1,
  memoryTab = 0,
  generation = 0,
  seq = 0,
  timer,
  noticeTimer,
  polling = false;
let trainingPlan = null;
let selectedRun = "",
  points = [],
  logs = [],
  jobId = 0,
  metric = "loss",
  hw,
  issuePage = 0;
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const t = (s, en) => (lang === "en" ? en || boot?.en[s] || s : s);
const num = (n) => (typeof n === "number" && lang === "es" ? String(n).replace(".", ",") : n);
const icon = (name) =>
  name
    ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${boot.icons[name]}"/></svg>`
    : "";
const btn = (title, action, kind = "", symbol = "", disabled = false) =>
  `<button type="button" class="${kind}" data-action="${esc(action)}" ${disabled ? "disabled" : ""}>${icon(symbol)}${esc(title)}</button>`;
const language = () =>
  `<select aria-label="Language" id="language" class="language"><option value="es" ${lang === "es" ? "selected" : ""}>Español</option><option value="en" ${lang === "en" ? "selected" : ""}>English</option></select>`;
const brand =
  '<div class="brand"><img class="logo" src="brand/spiral.svg" alt=""><span>Diffusion Wave <span class="accent">Trainer</span></span></div>';
const help = (s) => `<p class="help">${esc(s)}</p>`;
const hint = (s) => `<div class="hint">${esc(s)}</div>`;
const pair = (k, v, cls = "") =>
  `<div class="pair"><span>${esc(k)}</span><b class="${cls}" title="${esc(v)}">${esc(v)}</b></div>`;
const card = (title, ...content) =>
  `<div class="card stack">${title ? `<h2>${esc(title)}</h2>` : ""}${content.join("")}</div>`;
const group = (...rows) => `<div class="fields">${rows.join("")}</div>`;
const grid = (...cards) => `<div class="grid">${cards.join("")}</div>`;
const flex = (...parts) => `<div class="flex">${parts.join("")}</div>`;
const label = (s, control) => `<label class="field">${esc(t(s))}${control}</label>`;
const input = (k, s, decimal = false) =>
  label(
    s,
    `<input autocomplete="off" data-key="${k}" value="${esc(num(cfg[k]))}" ${typeof cfg[k] === "number" ? 'inputmode="' + (decimal ? "decimal" : "numeric") + '"' : ""}>`,
  );
const check = (k, s) =>
  `<label class="check"><input type="checkbox" data-key="${k}" ${cfg[k] ? "checked" : ""}>${esc(t(s))}</label>`;
const opts = (list, current) =>
  list
    .map(
      ([v, s]) =>
        `<option value="${esc(v)}" ${String(v) === String(current) ? "selected" : ""}>${esc(t(s))}</option>`,
    )
    .join("");
const select = (k, s, list) => label(s, `<select data-key="${k}">${opts(list, cfg[k])}</select>`);
const pathField = (k, s) =>
  `<div class="inline" style="align-items:end">${input(k, s)}${btn(t("Seleccionar carpeta"), "browse:" + k, "", "folder")}</div>`;
const period = (n, epoch) =>
  n + " " + t(epoch ? (n === 1 ? "Época" : "Épocas") : n === 1 ? "Paso" : "Pasos").toLowerCase();
const units = (k) =>
  select(k, "Unidad de guardado", [
    [false, "Pasos"],
    [true, "Épocas"],
  ]);
const curves = { constant: "Constante", linear: "Lineal", cosine: "Coseno", quadratic: "Cuadrática", exponential: "Exponencial" };
const shiftCurves = { constant: "Constante", linear: "Lineal", cosine: "Coseno", exponential: "Exponencial", staged: "Por etapas" };
const samplers = { uniform: "Uniforme estratificado", logit_normal: "Logit-Normal", dw_exp: "DW-expotencial" };
const dwShapes = { peak: "Pico ajustable", rising: "Ascendente", falling: "Descendente", bell: "Campana exponencial" };
const dwLimits = { dw_peak: 1, dw_left: 40, dw_right: 40, dw_uniform: 100, dw_start: 100, dw_height: 100, dw_end: 100, dw_center: 1 };
function shiftRange(c) {
  if (!c.shift_curve || c.shift_curve === "constant") return num(c.shift);
  const end = c.shift_curve === "staged" ? c.shift_stages.at(-1)?.[1] : c.shift_final;
  return num(c.shift) + " → " + num(end);
}
const names = [
  "Modelos",
  "Dataset",
  "Configuración",
  "Caché",
  "Entrenar",
  "Gráfica",
  "Salida",
  "Validación",
  "Historial",
];
const icons = ["folder", "data", "chip", "save", "play", "monitor", "image", "check", "clock"];

function notify(s) {
  const el = $("#notice");
  if (dialog.open) dialog.append(el);
  else document.body.append(el);
  el.textContent = s;
  el.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => {
    el.hidden = true;
  }, 6500);
}
dialog.onclose = () => {
  if ($("#notice")) document.body.append($("#notice"));
};
function modal(title, content, actions = "") {
  if ($("#notice")) document.body.append($("#notice"));
  dialog.innerHTML = `<div class="stack"><h2>${esc(title)}</h2>${content}<div class="actions">${btn(t("Cancelar", "Cancel"), "close")}${actions}</div></div>`;
  if (!dialog.open) dialog.showModal();
}
function connectionNotice() {
  page = -1;
  dialog.close();
  const message = connectionError === "private"
    ? t("Abre el enlace privado del notebook o de la terminal. Si ha caducado, genera otro enlace.", "Open the private link from the notebook or terminal. Generate another link if it expired.")
    : connectionError === "restart"
      ? t("El servidor sigue usando la versión anterior. Cuando termine el trabajo, cierra el servidor y vuelve a abrir el entrenador.", "The server is still using the previous version. Once the job finishes, restart the trainer.")
      : t("Revisa la conexión con el servidor.", "Check your connection to the server.");
  app.innerHTML = `<div id="home">${language()}<div class="homebody stack">${brand}
    ${card("", help(message), btn(t("Reintentar", "Retry"), "retry", "primary"))}</div></div>`;
}

async function connect() {
  const headers = {"X-DW-Client": "browser"};
  if (invite) headers["X-DW-Invite"] = invite;
  const response = await fetch("session", {method: "POST", credentials: "same-origin", headers, redirect: "error"});
  if (!response.ok) {
    connectionError = response.status === 401 ? "private" : response.status === 404 ? "restart" : "offline";
    throw Error(t("No se pudo abrir la sesión.", "Could not open the session."));
  }
  const data = await response.json();
  if (!data.session) throw Error(t("Revisa la conexión con el servidor.", "Check your connection to the server."));
  token = data.session;
  invite = connectionError = "";
  sessionStorage.removeItem(legacySession);
}

async function api(action, payload = {}, retry = true) {
  if (!token) {
    opening ??= connect().finally(() => { opening = null; });
    try {
      await opening;
    } catch (error) {
      connectionNotice();
      throw error;
    }
  }
  const current = token;
  const response = await fetch("api/" + action, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-DW-Token": current },
    body: JSON.stringify({ model: modelId, ...payload, lang }),
  });
  if (response.status === 401 && retry) {
    if (current === token) token = "";
    return api(action, payload, false);
  }
  if (!response.headers.get("content-type")?.includes("application/json"))
    throw Error(
      "HTTP " +
        response.status +
        " · " +
        t("Revisa la conexión con el servidor.", "Check your connection to the server."),
    );
  const data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}
const run = (promise) => promise.catch((err) => notify(err.message));
async function init(selected = "") {
  document.documentElement.lang = lang;
  const nextBoot = await api("init", {model: selected});
  clearTimeout(timer);
  seq++;
  generation++;
  boot = nextBoot;
  modelId = boot.model || "ideogram4.6";
  info = {};
  state = {};
  profile = selectedRun = "";
  trainingPlan = null;
  dirty = configured = modelsOK = false;
  memoryTab = 0;
  metric = "loss";
  points = [];
  logs = [];
  issuePage = 0;
  cfg = boot.cfg;
  jobId = boot.revision;
  if (boot.busy || boot.job) {
    state = await api("status");
    modelsOK = !state.dataset_only && (state.reviewed || datasetJob(state.job));
    configured = state.cached;
    points = state.points;
    logs = state.logs;
    if (points.length < state.count) state.busy = true;
    await refresh();
    if (state.job === "train") trainingPlan = info;
    openTrainer(
      boot.busy
        ? datasetJob(boot.job)
          ? 1
          : 5
        : datasetJob(boot.job)
          ? 1
          : boot.job === "cache" && info.cached
            ? 4
            : 5,
    );
  } else if (selected) openTrainer();
  else catalog();
}
function catalog() {
  page = -1;
  app.innerHTML = `<div id="home">${language()}<div class="homebody stack">${brand}<h2>${t("Modelos compatibles", "Supported models")}</h2>
    <div class="card model"><div class="modelicon">${icon("image")}</div><div class="stack spacer" style="gap:8px"><h2>Ideogram 4.6</h2>
    <div class="flex"><span class="tag">LoRA</span> ${t("Navegador", "Browser")}</div>${help(t("Full Fine-Tuning · Servidor (CLI)", "Full Fine-Tuning · Server (CLI)"))}</div>
    ${btn(t("Abrir entrenador", "Open trainer"), "enter:ideogram4.6", "primary", "play")}</div>
    <div class="card model"><div class="modelicon">${icon("monitor")}</div><div class="stack spacer" style="gap:8px"><h2>MiniMax H3</h2>
    <div class="flex"><span class="tag">LoRA</span> ${t("Vídeo y audio · Experimental", "Video and audio · Experimental")}</div>
    ${help("T2VA · I2VA · Ref2VA · Full Fine-Tuning (CLI)")}</div>
    ${btn(t("Abrir entrenador", "Open trainer"), "enter:minimax_h3", "primary", "play")}</div>
    <div class="card model"><div class="modelicon">${icon("image")}</div><div class="stack spacer" style="gap:8px"><h2>Krea 2</h2>
    <div class="flex"><span class="tag">LoRA</span><span class="tag">Full Fine-Tuning</span></div>
    ${help(t("Texto a imagen · Multi-GPU · Experimental", "Text to image · Multi-GPU · Experimental"))}</div>
    ${btn(t("Abrir entrenador", "Open trainer"), "enter:krea2", "primary", "play")}</div></div></div>`;
}
function openTrainer(target = 0) {
  app.innerHTML = `<div id="shell"><header>${btn("", "home", "square", "left")}${brand}<span class="profile"></span><div class="spacer"></div>
    ${language()}${btn(t("Abrir"), "open", "", "folder")}${btn(t("Guardar perfil"), "save", "", "save")}${btn(t("Guardar como"), "saveAs")}
    <div id="mobile">${btn(t("Menú", "Menu"), "mobile:nav")}${btn(t("Resumen"), "mobile:summary")}${btn(t("Volver", "Back"), "mobile:main")}</div></header>
    <div id="columns" data-view="main"><nav><div id="links"></div><div class="spacer"></div><div id="hardware"></div></nav>
    <main></main><aside><div class="between"><h2>${t("Resumen")}</h2><span class="tag">LoRA</span></div><div id="summary"></div><div id="next"></div></aside></div></div>`;
  $("header button").title = t("Cambiar de modelo");
  $("header button").setAttribute("aria-label", t("Cambiar de modelo"));
  go(target);
  drawHardware();
  run(hardware());
  if (page !== 0 || info.weights) run(refresh());
}
function allowed(n) {
  if (k2() && n === 7) return false;
  if (state.busy) return datasetJob(state.job) ? n === 1 : n === 5;
  if (h3() && boot.video_rules) {
    if (n === 1) return true;
    if ((!modelsOK || info.dataset_only) && [2, 3, 4, 6].includes(n)) return false;
  }
  return [true, modelsOK, info.count > 0, configured, info.cached, true, info.count > 0, true, true][n];
}
function renderNav() {
  if (page < 0) return;
  const links = names
    .map(
      (s, n) => (h3() || k2()) && n === 7 ? "" : (
          n === 0 || n === 6 ? `<div class="kicker">${t(n === 0 ? "Entrenamiento" : "Herramientas")}</div>` : "") +
        btn(
          (n < 6 ? n + 1 + "   " : "") + t(s),
          "go:" + n,
          n === page ? "active" : "flat",
          icons[n],
          !allowed(n),
        ),
    )
    .join("");
  if ($("#links").dataset.rendered !== links) {
    $("#links").innerHTML = links;
    $("#links").dataset.rendered = links;
  }
  for (const b of document.querySelectorAll("header button"))
    b.disabled = state.busy && ["open", "home"].includes(b.dataset.action);
}
function go(target) {
  page = target;
  $("#columns").dataset.view = "main";
  $("main").scrollTop = $("#columns").scrollTop = 0;
  renderPage();
}
async function refresh() {
  const ticket = ++seq;
  let result;
  try {
    result = await api("summary", { cfg, weights: page === 0 });
  } catch (err) {
    if (ticket === seq) {
      info = {};
      renderSummary();
    }
    throw err;
  }
  if (ticket !== seq) return;
  info = result;
  renderSummary();
  if (h3() && page === 1 && !state.busy && !state.result) review();
}
function modelFields() {
  return pathField("models", t("Carpeta de modelos", "Models folder")) +
    `<div class="between"><h2>${t("Componentes", "Components")}</h2>${btn(t("Actualizar"), "refreshWeights", "", "refresh")}</div>
    <section id="weights"></section>`;
}
function showSelectors(rows) {
  const el = $("#weights");
  if (!el) return;
  const html = (rows || []).map(row => {
    const current = row.options.find(o => o.name === row.selected);
    const missing = !current && (!row.optional || row.selected);
    const options = row.options.map(o => [o.name, o.name]);
    if (missing) options.unshift([row.selected, row.selected + " · " + t("No encontrado")]);
    if (row.optional) options.unshift(["", "Desactivado"]);
    const name = row.label === "VAE · Video" ? t("VAE · Vídeo", "VAE · Video") :
      row.label.replace("Training Adapter", t("LoRA de ayuda", "Training Adapter"));
    const subtitle = missing ? t("Ausente o incompatible", "Missing or incompatible") :
      row.directory ? t("Carpeta", "Folder") : current ? num(+(current.size / 2 ** 30).toFixed(2)) + " GiB" : t("Opcional", "Optional");
    return `<label class="field"><span class="between"><span>${esc(name)}</span><small class="${missing ? "warn" : ""}">${esc(subtitle)}</small></span>
      <select data-component="${esc(row.key)}" title="${esc(row.selected)}">${opts(options, row.selected)}</select></label>`;
  }).join("") + (info.components || []).filter(k => ["processor", "tokenizer"].includes(k)).map(k =>
    pair(k === "processor" ? t("Procesador", "Processor") : t("Tokenizador", "Tokenizer"),
      info.weights?.[k] ? t("Disponible", "Available") : t("No encontrado"), info.weights?.[k] ? "" : "warn")).join("");
  if (el.dataset.rendered !== html) {
    el.innerHTML = html;
    el.dataset.rendered = html;
  }
}
function renderSummary() {
  if (page < 0) return;
  const c = cfg,
    s = info,
    dash = "—",
    heading = (title) => `<div class="kicker">${t(title)}</div>`;
  const value = (k, v, cls) => pair(t(k), v ?? dash, cls);
  $(".profile").textContent = (profile || c.name) + (dirty ? "  •" : "");
  $(".profile").title = $(".profile").textContent;
  const section = $("#summary"),
    top = section.scrollTop;
  showSelectors(s.selectors);
  $("aside .tag").textContent = c.full ? "Full" : "LoRA";
  section.innerHTML =
    value("Modelo", h3() ? "MiniMax H3" : k2() ? "Krea 2" : "Ideogram 4.6") +
    (k2() ? value("DiT", c.dit_file) + value("GPU", c.gpus) +
      (c.full ? "" : value(t("Bloques base en RAM", "Base blocks in RAM"), (c.stream ? c.ram_blocks : 0) + " / 28")) : "") +
    (h3() ? value(t("Modo", "Mode"), h3Family(c.mode)) +
      (h3Native(c) ? value(t("Pesos", "Weights"), "INT8 ConvRot") +
        value(t("Adaptador", "Adapter"), "Ref2VA v3 × " + num(c.adapter_strength)) : "") +
      (h3Family(c.mode) === "I2VA" ? value(t("Imagen", "Image"), h3Frames().find(([id]) => id === c.mode)?.[1]) : "") +
      value("GPU", c.gpus) +
      value(t("Lectura por bloques", "Block streaming"), c.stream ? t("Sí") : "No") : "") +
    value("Dataset", s.dataset) +
    value("Ejemplos", s.count || 0) +
    value("Resolución", t("Nativa")) +
    heading("Entrenamiento") +
    value("Duración", period(c.steps, c.epochs)) +
    value("Repeticiones", c.repeats) +
    value("Lote × acumulación", c.batch_size + " × " + c.accumulate) +
    value("Lote efectivo", c.batch_size * c.accumulate) +
    value("Actualizaciones", s.steps) +
    value("Semilla", c.seed) +
    (c.resume ? value("Reanudar desde", s.start == null ? dash : s.start + (s.step_base || 0)) : "") +
    (c.stage_source ? value("Nueva etapa", t(c.keep_optimizer ? "Optimizador conservado" : "Optimizador nuevo")) : "") +
    (s.epoch_base && c.epochs ? value("Épocas acumuladas", (s.epoch_base + 1) + " – " + (s.epoch_base + c.steps)) : "") +
    (s.step_base && s.steps ? value("Pasos acumulados", (s.step_base + 1) + " – " + (s.step_base + s.steps)) : "") +
    heading(c.full ? "Full Fine-Tuning" : "LoRA y memoria") +
    (c.full ? value("Bloques", "28 / 28") : value("Rango / Alfa", c.rank + " / " + num(c.alpha)) +
    value("Bloques", c.blocks.length + " / " + blockCount()) +
    value("Proyecciones", c.blocks.length * c.projections.length)) +
    value("Parámetros", s.parameters?.toLocaleString("fr-FR")) +
    (c.adapter
      ? value("Training Adapter", (boot.adapter_labels?.[c.adapter] || c.adapter_file) + " × " + num(c.strength))
      : "") +
    value("Gradient Checkpointing", c.recompute ? t("Sí") : "No") +
    (h3() ? "" : value(vramLabel(), s.vram ? s.vram + " GiB" : dash)) +
    heading("Optimización") +
    value("Optimizador", boot.optimizers[c.optimizer]) +
    (s.optimizer_mb != null ? value(t("Estado estimado", "Estimated state"), s.optimizer_mb >= 1024 ?
      num(+(s.optimizer_mb / 1024).toFixed(2)) + " GiB" : num(s.optimizer_mb) + " MiB") : "") +
    value(c.lr_curve === "exponential" ? "LR inicial" : "Tasa de aprendizaje", num(c.lr)) +
    value("Curva de LR", t(curves[c.lr_curve])) +
    (c.lr_curve === "exponential" ? value("LR final", num(c.lr_final)) :
      c.lr_curve !== "constant" ? value("LR final", c.lr_end_percent + " %") : "") +
    (c.warmup ? value("Warmup", period(c.warmup, false)) : "") +
    (h3() ? value("Shift · video / audio", num(c.shift) + " / " + num(c.audio_shift)) +
      value(t("Peso del audio", "Audio weight"), num(c.audio_weight)) :
      (c.shift_curve ? value("Curva de Shift", t(shiftCurves[c.shift_curve])) : "") + value("Shift de ruido (σ)", shiftRange(c))) +
    (c.timestep_sampling ? value("Muestreo de ruido", t(samplers[c.timestep_sampling])) +
      (c.timestep_sampling === "dw_exp" ? value("Forma DW", t(dwShapes[c.dw_shape]) + (c.dw_shape === "peak" ? " · " + num(c.dw_peak) : "")) +
        (c.dw_shape === "bell" ? value("Pesos DW", [c.dw_start, c.dw_height, c.dw_end].map(num).join(" → ")) +
          value("Posición (σ)", num(c.dw_center)) : value("Mezcla uniforme", num(c.dw_uniform) + " %")) : "") +
      value("Descarte de captions", num(+(c.caption_dropout * 100).toFixed(4)) + " %") +
      (c.full ? "" : value("EMA", c.ema ? num(c.ema_decay) + (c.ema_cpu ? " · RAM" : " · GPU") : t("Desactivado"))) : "") +
    heading("Guardado") +
    value(c.full ? t("DiT cada", "DiT every") : "LoRA cada", period(c.lora_every, c.lora_by_epoch)) +
    value(fileCountLabel(), s.saves === 0 ? t("Ninguno") : s.saves, s.saves === 0 ? "warn" : "") +
    (c.ema ? value("Copias EMA", s.saves) : "") +
    value("Checkpoint cada", c.save_checkpoints ? period(c.save, c.save_epochs) : t("Desactivado")) +
    (c.prune_checkpoints ? value("Conservar últimos", c.keep_checkpoints) : "") +
    (k2() && s.disk_gib != null ? value(t("Disco estimado", "Estimated disk"), num(s.disk_gib) + " GiB") : "");
  section.scrollTop = top;
  let next =
    !modelsOK || page === 0
      ? ["Comprobar modelos", "models"]
      : !s.count
        ? ["Revisar dataset", "review"]
        : page === 1
          ? ["Configurar entrenamiento", "go:2"]
          : page === 2 || page === 6 || !configured
            ? ["Continuar a caché", "settings"]
            : !s.cached
              ? ["Preparar caché", "ask:cache"]
              : page === 4
                ? ["Revisar ejecución", "ask:train"]
                : ["Ir a entrenamiento", "go:4"];
  const h3Review = h3() && boot.video_rules && page === 1;
  if (h3Review && (!modelsOK || s.dataset_only))
    next = !modelsOK && s.count ? ["Modelos", "go:0"] : ["Revisar dataset", "review"];
  const status = state.busy
    ? t("En curso")
    : h3Review && (!modelsOK || s.dataset_only)
      ? (s.count ? t("Solo dataset", "Dataset only") : t("Datos por validar"))
      : !modelsOK
      ? t("Modelos")
      : !s.count
        ? t("Datos por validar")
        : s.cached
          ? t("Caché disponible")
          : t("Datos validados");
  const detail = s.count
    ? s.buckets +
      " " +
      (s.buckets === 1 ? "bucket" : "buckets") +
      " · " +
      s.tokens +
      " " +
      (h3() ? t("tokens de vídeo", "video tokens") : t("tokens de imagen", "image tokens"))
    : h3Review ? t("Se revisarán las cabeceras y los tiempos de los clips.", "Clip headers and timing will be checked.")
      : t("Comprueba las rutas y los pesos originales.");
  const foot =
    `<strong class="accent">${status}</strong>${help(detail)}` +
    (state.busy
      ? datasetJob(state.job)
        ? btn(t("Cancelar"), "control:cancel")
        : btn(t("Gráfica"), "go:5")
      : btn(t(next[0]), next[1], "primary"));
  for (const el of document.querySelectorAll("#next,.mobileNext")) {
    if (el.dataset.rendered !== foot) {
      el.innerHTML = foot;
      el.dataset.rendered = foot;
    }
  }
  if ($("#plan")) $("#plan").innerHTML = plan();
  const bases = $("#kreaMemory");
  if (bases) bases.innerHTML = (s.gpu_base || []).map((gib, i) =>
    pair("GPU " + i + " · " + t("VRAM base", "Base VRAM"), num(gib) + " GiB")).join("") +
    (cfg.stream && s.ram_weights != null ? pair(t("Pesos base en RAM", "Base weights in RAM"), num(s.ram_weights) + " GiB") : "");
  if ($("#outputPath")) $("#outputPath").textContent = s.directory || dash;
  if ($("#preview")) plot($("#preview canvas"), s.curve || []);
  if ($("#shiftPreview")) drawShiftPreview();
  if ($("#noiseBins")) drawNoise();
  renderNav();
}
function plan() {
  const s = info;
  if (s.problem) return hint(s.problem);
  if (!s.count) return "";
  return (
    hint(
      s.epoch_size +
        " " +
        (h3() ? t("clips por época", "clips per epoch") : t("imágenes por época", "images per epoch")) +
        " · " +
        s.total +
        " " +
        (h3() ? t("clips en total", "clips total") : t("imágenes en total", "images total")) +
        " · " +
        s.checkpoints +
        " checkpoints",
    ) + `<p class="wrap ${s.saves ? "accent" : "warn"}">${esc(s.next_file || t("Sin guardados previstos"))}</p>` +
    (s.next_ema_file ? `<p class="wrap">ema/${esc(s.next_ema_file)}</p>` : "")
  );
}
function drawHardware() {
  if (!$("#hardware")) return;
  const g = hw?.gpu || {},
    colors = ["#48dfbf", "#f1c566", "#ff9458", "#7abaff", "#b18fff"];
  const meters = [
    ["GPU", g.utilization],
    ["VRAM", hw?.vram],
    ["TEMP", g.temperature],
    ["CPU", hw?.cpu],
    ["RAM", hw?.ram],
  ];
  $("#hardware").innerHTML =
    `<h3>${esc(g.name || t("GPU sin lectura"))}</h3>` +
    (g.total ? help(g.free?.toFixed(1) + " / " + g.total.toFixed(1) + " GiB " + t("libres", "free")) : "") +
    meters
      .map(
        ([n, v], i) =>
          `<div class="meter"><span>${n}</span><i><em style="--color:${colors[i]};--pct:${Math.min(v || 0, 100)}%"></em></i><b>${v == null ? "—" : Math.round(v) + (i === 2 ? "°C" : "%")}</b></div>`,
      )
      .join("");
}
async function hardware() {
  if (page >= 0 && token) {
    hw = await api("hardware");
    drawHardware();
  }
}

const tabbar = (items) =>
  '<div class="tabs">' +
  items.map((k, i) => btn(t(k), "tab:" + i, memoryTab === i ? "active" : "flat")).join("") +
  "</div>";
const recompute = () =>
  check("recompute", "Gradient Checkpointing") +
  help(t("Recalcula las activaciones de cada bloque para ahorrar VRAM. Puede aumentar el tiempo por paso."));
const outputControls = () =>
  group(input("lora_every", cfg.full ? t("Guardar DiT cada", "Save DiT every") : "Guardar LoRA cada"), units("lora_by_epoch")) + '<div id="plan" class="stack"></div>';
const stagesAvailable = () => !h3() && "stage_source" in cfg;
function stageDetails() {
  return hint(cfg.stage_source) +
    help(t("Revisa el dataset. Indica solo la duración adicional. La numeración continúa desde el origen.")) +
    (cfg.stage_source.toLowerCase().endsWith(".safetensors")
      ? help(t("El LoRA solo contiene pesos. Revisa el adaptador de entrenamiento antes de continuar."))
      : check("keep_optimizer", "Conservar estado del optimizador") +
        help(t("La casilla conserva los momentos y los pasos internos del optimizador. La curva de LR comienza de nuevo."))) +
    flex(btn(t("Comenzar desde cero"), "clearResume"));
}
function shiftEditor() {
  if (!cfg.shift_curve) return input("shift", "Shift de ruido (σ)", true);
  const staged = cfg.shift_curve === "staged", fixed = cfg.shift_curve === "constant";
  const fields = group(select("shift_curve", "Curva de Shift", Object.entries(shiftCurves)),
    input("shift", fixed ? "Shift de ruido (σ)" : "Shift inicial", true),
    fixed || staged ? "" : input("shift_final", "Shift final", true));
  const rows = cfg.shift_stages.map(([pct, v], i) => {
    const cell = (column, val) => `<input data-stage="${i}" data-column="${column}" inputmode="${column ? "decimal" : "numeric"}" value="${esc(num(val))}">`;
    return `<div class="shift-row">${label("Desde (%)", cell(0, pct))}${label("Shift", cell(1, v))}${btn(t("Quitar"), "removeShift:" + i, "", "", cfg.shift_stages.length === 1)}</div>`;
  }).join("");
  const changes = staged ? help(t("Cada cambio se aplica desde el porcentaje indicado hasta el siguiente.")) + rows +
    flex(btn(t("Añadir cambio"), "addShift", "", "", cfg.shift_stages.length >= 100)) :
    fixed ? "" : group(input("shift_start_percent", "Inicio de transición (%)"), input("shift_end_percent", "Fin de transición (%)"));
  return `<div class="shift-layout"><div class="stack">${fields}${changes}</div>
    <div class="stack" id="shiftPreview"><div class="between"><strong>${t("Vista previa del Shift")}</strong><span class="accent"></span></div>
    <canvas role="img" aria-label="${t("Vista previa del Shift")}"></canvas></div></div>`;
}
function drawShiftPreview() {
  const data = info.shift_preview || [];
  const text = data.length ? fmt(data[0][1]) + (data.length > 1 ? " → " + fmt(data.at(-1)[1]) : "") : "—";
  $("#shiftPreview span").textContent = text;
  const canvas = $("#shiftPreview canvas");
  canvas.setAttribute("aria-label", t("Vista previa del Shift") + " · " + text);
  plot(canvas, data.map((p) => p[1]), data.map((p) => p[0]));
}
function drawNoise() {
  const canvas = $("#noiseBins"), bins = info.noise_bins || [];
  const shares = $("#dwShares");
  if (shares) {
    const q = bins.length / 4;
    const regions = [[0, q, "Bajo"], [q, 3 * q, "Medio"], [3 * q, bins.length, "Alto"]];
    shares.innerHTML = bins.length ? regions.map(([start, end, name]) => {
      const pct = bins.slice(start, end).reduce((a, b) => a + b, 0);
      const range = num(start / bins.length) + "–" + num(end / bins.length);
      return `<div>${esc(t(name))} · ${range}<b>${num(+pct.toFixed(2))} %</b></div>`;
    }).join("") : "";
  }
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = window.devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  const stats = $("#noiseStats");
  stats.textContent = "";
  canvas.onpointermove = canvas.onpointerleave = null;
  if (!bins.length || w < 65) return;
  const ctx = canvas.getContext("2d"), width = w - 62, peak = Math.max(...bins);
  const pct = v => num(+v.toFixed(2)) + " %";
  const summary = t("Máximo por barra") + " · " + pct(peak) + "  ·  " + t("Total") + " " + pct(bins.reduce((a, b) => a + b, 0));
  stats.textContent = summary;
  canvas.setAttribute("aria-label", t("Distribución del ruido") + " · " + summary);
  canvas.onpointermove = e => {
    const i = Math.floor(e.offsetX * bins.length / width);
    stats.textContent = i >= 0 && i < bins.length ?
      "σ " + num(i / bins.length) + "–" + num((i + 1) / bins.length) + " · " + pct(bins[i]) : summary;
  };
  canvas.onpointerleave = () => { stats.textContent = summary; };
  ctx.scale(scale, scale);
  ctx.font = "12px Manrope";
  ctx.fillStyle = "#aebed9";
  for (let i = 0; i <= 4; i++) {
    const y = 10 + (h - 34) * i / 4;
    ctx.fillStyle = "#293854";
    ctx.fillRect(0, y, width, 1);
    ctx.fillStyle = "#aebed9";
    ctx.fillText(pct(peak * (4 - i) / 4), width + 7, y + 4);
    ctx.fillText(num(i / 4), width * i / 4, h - 4);
  }
  ctx.fillStyle = "#44b5d4";
  bins.forEach((pct, i) => {
    const bar = (h - 34) * pct / peak;
    ctx.fillRect(i * width / bins.length, h - 24 - bar, Math.max(1, width / bins.length - 1), bar);
  });
}
function kreaHardware(withCheckpointing = false) {
  return card(t("Distribución del DiT", "DiT placement"),
    input("gpus", t("Cantidad de GPU (1–28)", "GPU count (1–28)")),
    help(t("Los 28 bloques se reparten entre las GPU visibles en orden. El lote es compartido y la caché usa la primera GPU.",
           "The 28 blocks are split across visible GPUs in order. All GPUs share one batch. Caching uses the first GPU.")),
    withCheckpointing ? recompute() : "",
    cfg.full ? help(t("VRAM mínima por GPU sin activaciones. Cada DiT exportado ocupa unos 24 GiB.",
                      "Minimum VRAM per GPU before activations. Each exported DiT takes about 24 GiB.")) :
      check("stream", t("Mover pesos base a RAM", "Offload base weights to RAM")) +
      (cfg.stream ? input("ram_blocks", t("Bloques base en RAM (1–28)", "Base blocks in RAM (1–28)")) : "") +
      help(t("Cada bloque en RAM libera unos 0,81 GiB de VRAM y añade transferencias. Activa Gradient Checkpointing y conserva todos los bloques seleccionados para LoRA.",
             "Each block in RAM frees about 0.81 GiB of VRAM and adds transfers. This enables gradient checkpointing and keeps all selected LoRA blocks.")) +
      help(t("La estimación excluye activaciones y memoria temporal.",
             "The estimate excludes activations and temporary memory.")),
    '<div id="kreaMemory" class="stack"></div>');
}
function loraSettings() {
  if (cfg.full) return "";
  const preset = projectionSets().findIndex(list => String(list) === String(cfg.projections));
  const labels = h3() ? ["QKV", "Salida (O)", "MLP · FC1", "MLP · FC2"] :
    ["QKV fusionada", "Salida (O)", "W1", "W2", "W3"];
  const choices = boot.projections.map((p, i) =>
    `<label class="check"><input type="checkbox" data-proj="${esc(p)}" ${cfg.projections.includes(p) ? "checked" : ""}>${esc(k2() ? p : t(labels[i]))}</label>`
  );
  return card(t("Configuración LoRA"),
    !k2() && cfg.timestep_sampling ? btn(t("Preset oficial · Ideogram 4.6"), "official", "", "", state.busy) : "",
    h3() && h3Native(cfg) && !cfg.resume ? btn(t("Aplicar ajuste RTX 5090", "Apply RTX 5090 settings"),
      "ref5090", "", "", state.busy) : "",
    group(input("rank", "Rango"), input("alpha", "Alfa", true)),
    label("Proyecciones", `<select id="preset">${opts([
      [0, "Atención y MLP"], [1, "Atención"], [2, "MLP"], [-1, "Personalizado"],
    ], preset)}</select>`),
    `<div id="projectionChoices" ${preset < 0 ? "" : "hidden"}>${flex(...choices)}</div>`,
    btn(cfg.blocks.length + " / " + blockCount() + " · " + t("Bloques del DiT"), "blocks"));
}
function learningSettings() {
  const exponential = cfg.lr_curve === "exponential";
  const end = exponential ? input("lr_final", "LR final", true) :
    cfg.lr_curve === "constant" ? "" : input("lr_end_percent", "LR final (%)");
  return card(t("Curva de aprendizaje"),
    group(select("lr_curve", "Curva de LR", Object.entries(curves)), input("warmup", "Warmup en pasos")),
    group(input("lr", exponential ? "LR inicial" : "Tasa de aprendizaje", true), end),
    exponential ? help(t("Usa dos tasas positivas. Si hay warmup, el LR inicial se alcanza al terminarlo.")) : "",
    `<div id="preview"><canvas role="img" aria-label="${t("Curva de aprendizaje")}"></canvas></div>`);
}
function optimizerSettings() {
  return card(t("Optimizador"),
    select("optimizer", "Algoritmo", Object.entries(boot.optimizers)),
    cfg.optimizer === "adafactor" ?
      help(t("Adafactor factoriza el estado de las matrices. El LR limita el paso relativo y cada tensor ajusta su escala. Revisa el LR al cambiar desde AdamW.")) :
      group(input("beta1", "Beta 1", true), input("beta2", "Beta 2", true), input("eps", "Épsilon", true)),
    cfg.optimizer === "adamw_adv" ?
      help(t("AdamW_adv guarda los momentos en BF16 con redondeo estocástico. Los parámetros que actualiza siguen en FP32.")) : "",
    group(input("decay", "Decaimiento", true), input("clip", "Norma máxima", true)),
    cfg.full ? help(t("DiT FP32 · Cálculo BF16", "FP32 DiT · BF16 compute")) :
      cfg.timestep_sampling ? help(t("Base BF16 · LoRA FP32 · Autocast desactivado")) : "");
}
function dwControls() {
  const shape = select("dw_shape", "Forma DW", Object.entries(dwShapes));
  if (cfg.dw_shape === "bell") return group(shape, input("dw_center", "Posición (σ)", true)) +
    group(input("dw_start", "Peso inicial", true), input("dw_height", "Peso del pico", true), input("dw_end", "Peso final", true)) +
    group(input("dw_left", "Curvatura izquierda", true), input("dw_right", "Curvatura derecha", true)) +
    help(t("Los pesos son relativos. Con 1 → 10 → 1, cada extremo tiene una décima parte de la altura del pico antes del Shift.")) +
    help(t("Mueve el pico entre 0 y 1. Una curvatura mayor (0–40) estrecha ese lado de la campana."));
  const peak = cfg.dw_shape === "peak";
  const slope = cfg.dw_shape === "rising" ? "dw_left" : "dw_right";
  return group(shape, input("dw_uniform", "Mezcla uniforme (%)", true)) +
    (peak ? group(input("dw_peak", "Pico (σ)", true), input("dw_left", "Caída izquierda", true), input("dw_right", "Caída derecha", true)) :
      input(slope, "Pendiente", true)) +
    help(t(peak ? "Pico entre 0 y 1. Una caída mayor (0–40) reduce las muestras de ese lado." :
      "Ascendente favorece el ruido alto y descendente el bajo. Una pendiente mayor (0–40) acentúa el efecto.")) +
    help(t("La mezcla reparte del 0 al 100 % de las muestras de forma uniforme antes del Shift."));
}
function noiseSettings() {
  if (h3()) return card(t("Ruido y regularización"),
    group(input("shift", "Shift · video", true), input("audio_shift", "Shift · audio", true)),
    input("audio_weight", t("Peso del audio", "Audio weight"), true),
    help(t("Los dos shifts parten de los valores de los schedulers de H3. Las referencias quedan fuera de la pérdida.",
           "Both shifts start from H3 scheduler values. References are excluded from the loss.")));
  const shift = card(t("Ruido y regularización"), shiftEditor(),
    help(t("Shift 1 mantiene la distribución elegida. Un valor mayor favorece más ruido.")));
  if (!cfg.timestep_sampling) return shift;
  return shift + card(t("Muestreo de ruido"),
    group(select("timestep_sampling", "Distribución del ruido", Object.entries(samplers)),
      input("caption_dropout", "Descarte de captions", true)),
    cfg.timestep_sampling === "logit_normal" ? group(input("logit_mean", "Media logit", true), input("logit_std", "Desviación logit", true)) : "",
    help(k2() ? t("El descarte sustituye el caption por texto vacío. 0,1 equivale al 10 %.",
                  "Dropout replaces captions with empty text. 0.1 means 10%.") :
      t("El descarte omite juntos el texto y las referencias. 0,1 equivale al 10 %.")),
    cfg.timestep_sampling === "dw_exp" ? dwControls() : "",
    `<canvas id="noiseBins" role="img" aria-label="${t("Distribución del ruido")}"></canvas>`,
    '<div id="noiseStats"></div>',
    cfg.timestep_sampling === "dw_exp" ? '<div id="dwShares" aria-live="polite"></div>' : "",
    help(t("Cada barra representa uno de los 40 intervalos de ruido tras el Shift. La escala vertical se ajusta al máximo.")));
}
function settings() {
  const duration = card(t("Duración y lote"),
    group(select("epochs", "Duración", [[false, "Actualizaciones"], [true, "Épocas"]]),
      input("steps", cfg.stage_source ? "Cantidad en esta etapa" : "Cantidad total")),
    group(input("repeats", "Repeticiones"), input("seed", "Semilla")),
    group(input("batch_size", h3() ? t("Lote máximo de clips", "Maximum clip batch") : k2() ? t("Tamaño de lote", "Batch size") : "Tamaño de lote por GPU"),
      input("accumulate", "Acumulación de gradientes")),
    h3() ? help(t("Los clips con distinta geometría o distribución de tokens se calculan por separado y acumulan gradientes.",
                 "Clips with different geometry or token layouts run separately and accumulate gradients.")) : "",
    outputControls());
  const ema = cfg.timestep_sampling && !cfg.full ? card("EMA", check("ema", "Media móvil exponencial (EMA)"),
    cfg.ema ? input("ema_decay", "Decaimiento EMA", true) + check("ema_cpu", "Guardar la EMA en RAM") +
      help(t("Usar RAM ahorra VRAM y puede aumentar el tiempo por paso. La copia promediada se guarda en ema/.")) : "") : "";
  const execution = h3() ? h3Memory() : k2() ? kreaHardware(true) : card(t("Ejecución"), recompute());
  return `<div class="settings"><div class="settings-layout">
    <div class="stack">${duration}${loraSettings()}${h3() ? "" : execution}</div>
    <div class="stack">${learningSettings()}${optimizerSettings()}${ema}</div>
    <div class="stack">${noiseSettings()}${h3() ? execution : ""}</div>
  </div></div>`;
}
function memory() {
  const head = tabbar(k2() ? ["Caché", "Memoria"] : ["Caché", "Memoria", "Estrategias"]);
  if (memoryTab === 1)
    return (
      head +
      grid(
        card(
          cfg.full ? "Full Fine-Tuning" : "LoRA · BF16",
          pair(vramLabel(), info.vram + " GiB"),
          pair(t("Optimizador"), info.optimizer_mb + " MiB"),
          help(
            t(
              "La VRAM base excluye las activaciones. Las resoluciones grandes pueden superar la memoria disponible.",
            ),
          ),
        ),
        card(t("Ejecución"), recompute()), k2() ? kreaHardware() : "",
      )
    );
  if (memoryTab === 2)
    return (
      head +
      grid(
        card(
          "LoRA",
          help(
            t(
              "El DiT BF16 reside en la GPU. Un lote mayor requiere más VRAM para las activaciones. Qwen y el VAE se liberan al terminar cada etapa de caché.",
            ),
          ),
          btn(t("Ajustar entrenamiento"), "go:2"),
        ),
        card(
          t("Servidor · Full Fine-Tuning"),
          help(
            t(
              "El ajuste completo se ejecuta mediante torchrun en el servidor de ocho B300. Este perfil está preparado para LoRA local.",
            ),
          ),
        ),
      )
    );
  return (
    head +
    grid(
      card(
        t("Preparación por etapas"),
        pair("1 · Qwen3-VL", info.count),
        pair("2 · VAE", info.count),
        help(t("Cada texto único se procesa una vez. Las imágenes originales y los captions quedan intactos.")),
        btn(t("Revisar dataset"), "go:1"),
      ),
      card(
        t("Caché"),
        pathField("cache", "Carpeta de caché"),
        k2() ? help(t("Los textos y latentes se guardan en disco en text/ e images/. Durante el entrenamiento solo se lee el lote actual.",
                      "Text features and latents are stored on disk in text/ and images/. Training reads only the current batch.")) : "",
        select("refresh", "Política", [
          [0, "Reutilizar entradas válidas"],
          [1, "Regenerar textos"],
          [2, "Regenerar latentes"],
          [3, "Reconstruir todo"],
        ]),
        info.cached ? hint(t("Caché disponible")) : "",
      ),
    )
  );
}
function output() {
  return grid(
    card(
      cfg.full ? t("Modelos completos", "Full models") : t("LoRA automáticos"),
      outputControls(),
      '<p id="outputPath" class="wrap"></p>',
      btn(t("Ver archivos", "View files"), "files", "", "folder"),
    ),
    card(
      t("Checkpoints de reanudación"),
      check("save_checkpoints", "Guardar checkpoints"),
      cfg.save_checkpoints
        ? group(input("save", "Guardar checkpoint cada"), units("save_epochs")) +
            help(t("Se guarda también el último paso, al pausar y al detener.")) +
            check("prune_checkpoints", "Eliminar checkpoints antiguos automáticamente") +
            (cfg.prune_checkpoints ? input("keep_checkpoints", "Cantidad de checkpoints que se conservan") : "")
        : help(
            t("La pausa solo conserva el progreso en memoria. Al detener, no podrás reanudar desde ese paso."),
          ),
    ),
    h3() || k2() ? "" : card(
      t("Validación adicional"),
      check("stage_final", "Preparar validación al finalizar"),
      cfg.save_checkpoints && cfg.stage_final
        ? check("stage_every_save", "También en cada checkpoint programado")
        : "",
      help(t("Los LoRA de output siempre pasan las comprobaciones básicas.")),
    ),
    cfg.stage_source ? card(t("Nueva etapa"), stageDetails()) : card(
      t("Reanudar entrenamiento"),
      pathField("resume", "Carpeta del checkpoint · step-XXXXXXXX"),
      flex(btn(t("Desde historial"), "go:8", "", "clock"), btn(t("Comenzar desde cero"), "clearResume")),
    ),
  );
}
function pageBody() {
  if (k2() && page === 0)
    return grid(card("Krea 2 · " + t("Texto a imagen", "Text to image"),
      input("name", "Nombre de ejecución"),
      select("full", t("Tipo de entrenamiento", "Training type"), [[false, "LoRA"], [true, "Full Fine-Tuning"]]),
      cfg.resume ? hint(cfg.resume) + flex(btn(t("Comenzar desde cero"), "clearResume")) : "",
      help(cfg.full ? t("DiT completo · 12.820 millones de parámetros. Revisa las GPU, el LR y el intervalo de guardado.",
                        "Full DiT · 12.82 billion parameters. Check GPUs, learning rate and save interval.") :
        t("LoRA sobre el DiT congelado. Krea 2 RAW no requiere LoRA de ayuda.", "LoRA on the frozen DiT. Krea 2 RAW needs no training adapter.")),
      flex(btn(t("Desde historial"), "go:8", "", "clock"), btn(t("Restaurar perfil inicial"), "reset"))),
      card(t("Pesos locales", "Local weights"), modelFields()));
  if (k2() && page === 4)
    return grid(card(cfg.full ? "Krea 2 · Full Fine-Tuning" : "Krea 2 · LoRA",
      hint(cfg.dit_file), pair("GPU", cfg.gpus), pair(t("Optimizador"), boot.optimizers[cfg.optimizer]),
      pair("LR", num(cfg.lr)), '<div id="plan" class="stack"></div>', btn(t("Ajustar entrenamiento"), "go:2")),
      card(t("Caché disponible"), hint(info.directory), btn(t("Salida"), "go:6", "", "folder")));
  if (h3()) {
    const body = h3Page();
    if (body !== null) return body;
  }
  switch (page) {
    case 0:
      return grid(
        card(
          t("Configuración"),
          input("name", "Nombre de ejecución"),
          stagesAvailable() ? (cfg.stage_source ? "<h2>" + t("Nueva etapa") + "</h2>" + stageDetails() :
            flex(btn(t("Desde historial"), "go:8", "", "clock"), btn(t("Nueva etapa desde LoRA"), "pickLora", "", "folder"))) :
            help(t("Reinicia el servidor para activar las nuevas etapas LoRA.", "Restart the server to enable new LoRA stages.")),
          btn(t("Restaurar perfil inicial"), "reset"),
        ),
        card(
          t("Pesos locales", "Local weights"),
          modelFields(),
          cfg.adapter ? input("strength", t("Intensidad del adaptador", "Adapter strength"), true) : "",
          cfg.adapter === 3 ? help(t("Ostris V1 · Rango 32 · 204 proyecciones con AdaLN. El auxiliar permanece congelado y no se exporta.")) : "",
          btn(t("Inspeccionar DiT en CPU"), "inspect", "", "chip"),
        ),
      );
    case 1:
      return (
        grid(
          card(
            t("Datos de entrenamiento"),
            pathField("data", "Carpeta del dataset"),
            cfg.stage_source ? help(t("Puedes mantener el mismo dataset o seleccionar otra resolución.")) : "",
            '<div id="characters"></div>',
            '<p id="outputPath" class="accent wrap"></p>',
            btn(t("Actualizar"), "reload", "", "refresh"),
          ),
          card(
            t("Resolución nativa estricta"),
            help(t("El ancho y el alto deben ser múltiplos de 16.")),
            help(
              t(
                "RGB de 8 bits, sin transparencia, animación ni giro EXIF. Cada imagen necesita un .txt con el mismo nombre.",
              ),
            ),
          ),
        ) + '<br><div id="review" class="stack"></div>'
      );
    case 2:
      return settings();
    case 3:
      return memory();
    case 4:
      return grid(
        card(
          t("Entrenamiento LoRA"),
          hint(cfg.name),
          '<div class="stack" id="plan"></div>',
          pair(t("Optimizador"), boot.optimizers[cfg.optimizer]),
          pair(t("Tasa de aprendizaje"), num(cfg.lr)),
          btn(t("Ajustar entrenamiento"), "go:2"),
        ),
        card(t("Caché disponible"), hint(info.directory), btn(t("Salida"), "go:6", "", "folder")),
      );
    case 5:
      return '<div id="monitor" class="monitor stack"></div>';
    case 6:
      return output();
    case 7:
      return grid(
        card(
          t("Validación local para ComfyUI"),
          '<div id="candidates"></div>',
          group(input("atol", "Tolerancia absoluta"), input("rtol", "Tolerancia relativa")),
          help(
            t(
              "Define ambas tolerancias según la variación de la referencia BF16. La publicación solo ocurre si las comparaciones pasan.",
            ),
          ),
          btn(t("Verificar y publicar"), "ask:verify", "", "check"),
        ),
      );
    case 8:
      return '<div id="history" class="stack"></div>';
  }
}
function renderPage() {
  const stamp = ++generation;
  $("main").innerHTML =
    "<h1>" +
    t(page === 5 ? "Gráfica de entrenamiento" : names[page]) +
    "</h1>" +
    pageBody() +
    '<div class="mobileNext"></div>';
  renderSummary();
  if (page === 0 && !info.weights) run(refresh());
  if (page === 1) {
    review();
    if (!h3()) run(characters(stamp));
    if (state.busy)
      for (const el of document.querySelectorAll("main .card input,main .card button")) el.disabled = true;
  }
  if (page === 5) monitor();
  if (page === 7 || page === 8) run(historyList(stamp));
}
async function characters(stamp) {
  const { names } = await api("folders", { path: cfg.data });
  if (stamp !== generation || !$("#characters")) return;
  if (state.busy) return;
  $("#characters").innerHTML = names.length
    ? label(
        "Personaje",
        `<select id="person">${opts([["", t("Todos los personajes")], ...names.map((n) => [n, n])], cfg.include[0] || "")}</select>`,
      )
    : "";
}
async function issues() {
  const stamp = generation;
  const r = await api("issues", { offset: issuePage * 200 });
  if (stamp !== generation || !$("#review") || state.result !== "issues") return;
  $("#review").innerHTML = card(
    t("Incidencias", "Issues") + " · " + r.count,
    h3() ? h3AudioAction() : "",
    h3() && boot.video_rules ? h3Issues(r.items) : `<pre>${esc(r.items.join("\n"))}</pre>`,
    flex(
      btn("←", "issues:-1", "", "", !issuePage),
      btn("→", "issues:1", "", "", (issuePage + 1) * 200 >= r.count),
      btn(t("Revisar dataset"), "review"),
    ),
  );
}
function review() {
  const el = $("#review");
  if (!el) return;
  if (h3() && state.job === "audio" && (state.busy || state.result || state.error)) {
    el.innerHTML = h3AudioProgress();
    return;
  }
  if (state.busy) {
    el.innerHTML = hint(t("Revisando archivos") + " · " + state.progress.join(" / "));
    return;
  }
  if (state.result === "issues") {
    run(issues());
    return;
  }
  if (h3() && boot.video_rules) {
    el.innerHTML = h3ReviewResult();
    return;
  }
  el.innerHTML = info.count
    ? flex(hint(t("Datos validados") + " · " + info.count), btn(t("Volver a revisar"), "review"))
    : help(t("La revisión lee cabeceras y captions. Solo se mostrarán las incidencias."));
}
let runs = [];
async function historyList(stamp) {
  const records = await api("history");
  if (stamp !== generation) return;
  runs = records;
  if (page === 7) {
    const files = runs.flatMap((r) => r.candidates);
    $("#candidates").innerHTML = files.length
      ? label(
          t("Candidato", "Candidate"),
          '<select id="candidate">' +
            opts(
              files.map((p) => [p, p]),
              files[0],
            ) +
            "</select>",
        )
      : help(t("Sin candidatos de LoRA"));
    $('[data-action="ask:verify"]').disabled = !files.length;
  } else {
    $("#history").innerHTML =
      flex(btn(t("Actualizar"), "reload", "", "refresh"),
        stagesAvailable() ? btn(t("Nueva etapa desde LoRA"), "pickLora", "", "folder") : "") +
      (runs.length
        ? runs
            .map((r, i) =>
              card(
                r.name,
                r.checkpoints.length
                  ? label(
                      "Checkpoint",
                      `<select id="cp${i}">${opts(
                        r.checkpoints.map((p) => [p, p.split("/").pop()]),
                        r.checkpoints[0],
                      )}</select>`,
                    )
                  : help(t("Sin checkpoint completo")),
                flex(
                  btn(t("Ver métricas"), "metrics:" + i),
                  btn(t("Duplicar perfil"), "copy:" + i, "", "", !r.profile),
                  btn(t("Cargar para reanudar"), "resume:" + i, "", "", !r.profile || !r.checkpoints.length),
                  stagesAvailable() && r.checkpoints.length ? btn(t("Nueva etapa"), "stage:" + i, "", "", !r.profile) : "",
                ),
              ),
            )
            .join("")
        : help(t("Las ejecuciones aparecerán aquí al comenzar el primer entrenamiento.")));
  }
}
function plot(canvas, data, positions = null) {
  if (!canvas) return;
  if (!data.length) {
    canvas.width = canvas.width;
    return;
  }
  const dpr = window.devicePixelRatio || 1,
    w = canvas.clientWidth,
    h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const width = Math.max(1, w - 78);
  let min = Infinity,
    max = -Infinity;
  for (const v of data) {
    if (Number.isFinite(v)) {
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
  }
  if (!Number.isFinite(min)) return;
  if (max === min) {
    const pad = Math.abs(min) * 0.1 || 1;
    min -= pad;
    max += pad;
  }
  ctx.font = "12px Manrope";
  ctx.fillStyle = "#aebed9";
  ctx.strokeStyle = "#293854";
  for (let i = 0; i <= 4; i++) {
    const y = 10 + ((h - 34) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
    ctx.fillText(num(Number((max - ((max - min) * i) / 4).toPrecision(4))), width + 7, y + 4);
  }
  ctx.strokeStyle = "#52cfe1";
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  const stride = Math.max(1, Math.floor(data.length / (width * 3)));
  const heightAt = (v) => 10 + ((max - v) / (max - min)) * (h - 34);
  for (let i = 0; i < data.length; i += stride) {
    const x = width * (positions ? positions[i] : i / Math.max(1, data.length - 1));
    ctx.lineTo(x, heightAt(data[i]));
  }
  ctx.lineTo(width, heightAt(data.at(-1)));
  ctx.stroke();
  const preview = positions !== null || data === info.curve;
  ctx.fillText(preview ? (info.step_base || 0) + 1 : points[0]?.step || 1, 0, h - 4);
  ctx.textAlign = "right";
  ctx.fillText(preview ? (info.step_base || 0) + info.steps : points.at(-1)?.step || data.length, width, h - 4);
}
const fmt = (v) => (Number.isFinite(v) ? num(+v.toPrecision(5)) : "—");
function epoch(p) {
  return p?.epoch_size ? (p.epoch_base || 0) + Math.ceil(p.position / p.epoch_size) : "—";
}
function remainingTime(remaining, samples) {
  const times = samples.slice(-50).map((p) => p.seconds).filter((s) => Number.isFinite(s) && s > 0);
  if (times.length < 3) return t("Calculando…", "Estimating…");
  const seconds = Math.ceil(remaining * times.reduce((sum, s) => sum + s, 0) / times.length);
  if (seconds >= 3600) return Math.floor(seconds / 3600) + " h " + Math.floor(seconds / 60) % 60 + " min";
  if (seconds >= 60) return Math.floor(seconds / 60) + " min " + seconds % 60 + " s";
  return seconds + " s";
}

function trainingProgress() {
  if (selectedRun || state.job !== "train" || !trainingPlan?.steps)
    return state.busy ? "<progress></progress>" : "";
  const total = trainingPlan.steps;
  const last = points.at(-1);
  const done = Math.min(total, last ? last.step - (last.step_base || 0) : (trainingPlan.start || 0));
  if (!state.busy && !points.length) return "";
  const percent = num(Math.floor(1000 * done / total) / 10) + " %";
  const bar = state.busy
    ? `<progress aria-label="${t("Entrenamiento")}" value="${done}" max="${total}"></progress>`
    : "";
  let eta = "";
  if (state.busy && state.pending !== "stop") {
    if (done === total) eta = t("Finalizando…", "Finishing…");
    else if (!state.paused)
      eta = t("Tiempo restante estimado", "Estimated time left") + " · " + remainingTime(total - done, points);
  }
  return `<div class="training-progress"><div class="between"><strong class="accent">${percent}</strong>
    <span>${esc(eta)}</span></div>${bar}</div>`;
}

function monitor() {
  const el = $("#monitor");
  if (!el) return;
  const last = points.at(-1);
  const hasShift = !h3() && Number.isFinite(last?.shift);
  const gpuKeys = k2() ? Object.keys(last || {}).filter(k => /^gpu_\d+_gib$/.test(k)) : [];
  if (metric.startsWith("gpu_") && (gpuKeys.length < 2 || !gpuKeys.includes(metric))) metric = "loss";
  const legacyShift = !h3() && !selectedRun && state.busy && state.job === "train" && !cfg.shift_curve;
  if (!hasShift && metric === "shift") metric = "loss";
  const title =
    selectedRun ||
    state.error ||
    (state.pending
      ? t("Acción pendiente al cerrar el paso")
      : state.paused
        ? t("En pausa", "Paused")
        : state.busy
          ? t("En curso")
          : state.result === "stopped"
            ? t("Detenido", "Stopped")
            : state.result === "done"
              ? t("Finalizado", "Finished")
              : t("Sin procesos activos"));
  const ctl =
    state.control && state.busy
      ? flex(
          cfg.save_checkpoints && state.job === "train"
            ? btn(
                t("Guardar checkpoint", "Save checkpoint"),
                "control:save",
                "",
                "save",
                !!state.pending || state.paused,
              )
            : "",
          btn(
            state.paused ? t("Continuar") : t("Pausar"),
            state.paused ? "control:continue" : "control:pause",
            "",
            "",
            !!state.pending,
          ),
          btn(t("Detener"), "ask:stop", "", "stop", !!state.pending),
        )
      : "";
  const summary = last
    ? '<div class="stats">' +
      [
        [t("Paso"), last.step],
        [t("Época"), epoch(last)],
        [t("Pérdida"), fmt(last.loss)],
        ["LR", fmt(last.lr)],
        ...(hasShift || legacyShift ? [[t("Shift actual"), fmt(last.shift ?? cfg.shift)]] : []),
        [speedUnit(), fmt(last.batch / last.seconds)],
        ["VRAM", fmt(last.vram)],
      ]
        .map(([k, v]) => `<div><small>${esc(k)}</small><b>${esc(v)}</b></div>`)
        .join("") +
      "</div>"
    : "";
  const rows = points
    .slice(-120)
    .reverse()
    .map(
      (p) =>
        "<tr>" +
        [p.step, epoch(p), fmt(p.loss), fmt(p.lr), ...(hasShift ? [fmt(p.shift)] : []), fmt(p.grad_norm), fmt(p.batch / p.seconds), fmt(p.vram)]
          .map((v) => "<td>" + esc(v) + "</td>")
          .join("") +
        "</tr>",
    )
    .join("");
  const scroll = $(".table")?.scrollTop || 0;
  el.innerHTML =
    card(
      title,
      trainingProgress(),
      summary,
      `<div class="inline"><select id="metric" aria-label="Metric">${opts(
        [
          ["loss", "Pérdida"],
          ...(h3() ? [["video_loss", t("Pérdida de vídeo", "Video loss")], ["audio_loss", t("Pérdida de audio", "Audio loss")]] : []),
          ["lr", "Tasa de aprendizaje"],
          ...(hasShift ? [["shift", "Shift"]] : []),
          ["grad_norm", "Norma"],
          ["vram", "VRAM"],
          ...(gpuKeys.length > 1 ? gpuKeys.map(k => [k, "VRAM · GPU " + k.split("_")[1]]) : []),
        ],
        metric,
      )}</select>${btn(t("Historial"), "go:8", "", "clock", state.busy)}</div>`,
      last ? "<canvas></canvas>" : help(t("Sin métricas registradas")),
      ctl,
    ) +
    card(
      t("Registro de actividad"),
      logs.length
        ? `<pre>${esc(
            logs
              .slice(-40)
              .reverse()
              .map((line) => {
                if (line.startsWith("{")) {
                  try {
                    return Object.entries(JSON.parse(line))
                      .map(([k, v]) => k + " " + v)
                      .join(" · ");
                  } catch {}
                }
                return t(line);
              })
              .join("\n"),
          )}</pre>`
        : "",
      rows
        ? `<div class="table"><table><thead><tr>${[t("Paso"), t("Época"), t("Pérdida"), "LR", ...(hasShift ? ["Shift"] : []), t("Norma"), speedUnit(), "GiB"].map((k) => "<th>" + k + "</th>").join("")}</tr></thead><tbody>${rows}</tbody></table></div>`
        : "",
    );
  if ($(".table")) $(".table").scrollTop = scroll;
  plot(
    $("#monitor canvas"),
    points.map((p) => p[metric]),
  );
}

function update(k, value, redraw = false) {
  const component = info.selectors?.find(row => row.key === k);
  cfg[k] = value;
  if (k.startsWith("shift")) info.shift_preview = [];
  dirty = true;
  if (component || ["models", "data", "include", "mode", "ref_format"].includes(k)) {
    configured = false;
    if (component) component.selected = value;
    info = component ? { selectors: info.selectors } : {};
    state.result = "";
    issuePage = 0;
    if (component || ["models", "mode", "ref_format"].includes(k)) modelsOK = false;
    if (k === "data") cfg.include = [];
  }
  if (["cache", "refresh", "caption_dropout"].includes(k)) info.cached = false;
  if (k === "caption_dropout") configured = false;
  if ("stage_final" in cfg && !cfg.save_checkpoints) {
    cfg.prune_checkpoints = false;
    cfg.stage_every_save = false;
  }
  if ("stage_final" in cfg && !cfg.stage_final) cfg.stage_every_save = false;
  if ((k2() || h3()) && !cfg.save_checkpoints) cfg.prune_checkpoints = false;
  if ((k2() || h3()) && k === "stream" && value) cfg.recompute = true;
  if ((k2() || h3()) && k === "recompute" && !value) cfg.stream = false;
  if (k2() && k === "full") {
    configured = modelsOK = false;
    if (value) Object.assign(cfg, {stream:false, ema:false});
    if (cfg.lr === (value ? 0.00005 : 0.000001)) cfg.lr = value ? 0.000001 : 0.00005;
    cfg.resume = "";
  }
  clearTimeout(timer);
  seq++;
  if (redraw) {
    const focus = page === 2 ? document.activeElement?.dataset.key : "";
    renderPage();
    if (focus) $(`[data-key="${focus}"]`)?.focus({preventScroll: true});
  } else renderSummary();
  if ((["mode", "ref_format"].includes(k) || (component && redraw)) && page === 0) return;
  timer = setTimeout(
    () =>
      run(
        refresh().then(() => {
          if (page === 1) review();
        }),
      ),
    120,
  );
}
document.addEventListener("change", (e) => {
  const x = e.target,
    k = x.dataset.key;
  if (x.dataset.component) {
    const key = x.dataset.component;
    const row = info.selectors.find(r => r.key === key);
    if (key === "adapter_file") cfg.adapter = row.options.find(o => o.name === x.value)?.variant || 0;
    update(key, x.value, key === "adapter_file");
  } else if (x.id === "language") {
    $("#notice").hidden = true;
    lang = x.value;
    localStorage.setItem("dw_language", lang);
    document.documentElement.lang = lang;
    if (!token) connectionNotice();
    else if (page < 0) catalog();
    else openTrainer(page);
  } else if (x.dataset.stage !== undefined) {
    const i = +x.dataset.stage, col = +x.dataset.column, v = Number(x.value.trim().replace(",", "."));
    const rows = cfg.shift_stages.map((r) => r.slice());
    if (!Number.isFinite(v) || v <= 0 || (!col && (!Number.isInteger(v) ||
        v <= (rows[i-1]?.[0] ?? 0) || v >= (rows[i+1]?.[0] ?? 101)))) {
      x.value = num(rows[i][col]);
      return notify(t("Usa porcentajes crecientes del 1 al 100 y valores de Shift positivos."));
    }
    rows[i][col] = v;
    update("shift_stages", rows);
  } else if (x.id === "person") update("include", x.value ? [x.value] : [], true);
  else if (x.id === "preset") {
    if (x.value === "-1") $("#projectionChoices").hidden = false;
    else update("projections", projectionSets()[+x.value], true);
  } else if (x.id === "metric") {
    metric = x.value;
    x.blur();
    plot(
      $("#monitor canvas"),
      points.map((p) => p[metric]),
    );
  } else if (x.dataset.proj)
    update(
      "projections",
      boot.projections.filter((p) => $('[data-proj="' + p + '"]').checked),
    );
  else if (k) {
    let value = x.value.trim();
    if (x.type === "checkbox") value = x.checked;
    else if (typeof cfg[k] === "boolean") value = value === "true";
    else if (typeof cfg[k] === "number") {
      const v = Number(value.replace(",", "."));
      if (["dw_center", "dw_start", "dw_height", "dw_end"].includes(k)) {
        const bell = { ...cfg, [k]: v };
        if (!value || !Number.isFinite(v) || v < 0 || v > dwLimits[k] || bell.dw_center <= 0 || bell.dw_center >= 1 ||
            !bell.dw_height || Math.max(bell.dw_start, bell.dw_end) > bell.dw_height) {
          x.value = num(cfg[k]);
          return notify(t("Usa pesos de 0 a 100. El pico debe ser positivo, igual o superior a ambos extremos y estar entre 0 y 1."));
        }
      }
      if (!value || !Number.isFinite(v) || (!["adapter_strength", "logit_mean"].includes(k) && v < 0) ||
          (k2() && ["gpus", "ram_blocks"].includes(k) && (!Number.isInteger(v) || v < 1 || v > 28)) ||
          (["logit_std", "lr", "lr_final"].includes(k) && !v) || (k === "caption_dropout" && v > 1) ||
          (k in dwLimits && v > dwLimits[k]) ||
          (k === "ema_decay" && (!v || v >= 1)) || (x.inputMode === "numeric" && !Number.isInteger(v))) {
        x.value = num(cfg[k]);
        notify(t("Revisa el número introducido. Se ha restaurado el valor anterior."));
        return;
      }
      value = v;
      if ((k === "shift" || k === "shift_final") && !v) {
        x.value = num(cfg[k]);
        return notify(t("Elige una curva de Shift y valores positivos."));
      }
      if ((k === "shift_start_percent" && v >= cfg.shift_end_percent) ||
          (k === "shift_end_percent" && (v > 100 || v <= cfg.shift_start_percent))) {
        x.value = cfg[k];
        return notify(t("El inicio debe ser menor que el fin, entre 0 y 100 %."));
      }
    }
    if (value !== cfg[k]) {
      update(
        k,
        value,
        [
          "adapter", "mode", "ref_format", "stream", "recompute", "full",
          "lr_curve", "shift_curve", "timestep_sampling", "dw_shape", "ema", "optimizer",
          "save_checkpoints",
          "stage_final",
          "prune_checkpoints",
          "data",
          "refresh",
        ].includes(k),
      );
      if (h3() && k === "mode")
        $(x.type === "radio" ? 'input[name="h3-mode"]:checked' : 'select[data-key="mode"]')?.focus({ preventScroll: true });
    }
  }
});
let folderKey = "",
  folderPath = "",
  draft = [];
async function browse(key, path) {
  const data = await api("folders", { path });
  folderKey = key;
  folderPath = data.path;
  modal(
    t("Seleccionar carpeta"),
    hint(folderPath) +
      '<div class="list">' +
      (folderPath !== "." ? btn("..", "up", "", "left") : "") +
      data.names.map((n) => btn(n, "dir:" + n, "", "folder")).join("") +
      "</div>",
    btn(t("Aplicar"), "choose", "primary"),
  );
}
function blocks() {
  modal(
    t("Bloques del DiT"),
    flex(btn(t("Todos"), "all"), btn(t("Ninguno"), "none")) +
      '<div class="blocks">' +
      Array.from({ length: blockCount() }, (_, i) => btn(i, "block:" + i, draft.includes(i) ? "active" : "")).join("") +
      "</div>",
    btn(t("Aplicar"), "applyBlocks", "primary"),
  );
}
async function loadProfile(payload, copy = false) {
  let next = payload.file ? cfg : await api("open", payload);
  if (payload.stage || payload.file) {
    next = await api("stage", { cfg: next, path: payload.stage || payload.file });
  } else if (copy) {
    next.resume = payload.resume || "";
    if ("stage_source" in next) Object.assign(next, { stage_source: "", keep_optimizer: false });
  }
  cfg = next;
  profile = copy ? "" : payload.name;
  dirty = copy;
  info = {};
  configured = modelsOK = false;
  state.result = "";
  memoryTab = 0;
  dialog.close();
  go(0);
  await refresh();
}
async function save(name, overwrite) {
  const result = await api("save", { cfg, name, overwrite });
  profile = result.name;
  dirty = false;
  dialog.close();
  renderSummary();
  notify(t("Perfil guardado"));
}
const questions = {
  cache: [
    "Preparar caché",
    "Ejecutar Qwen y el VAE. El entrenamiento se inicia por separado.",
    "Run Qwen and the VAE. Training starts separately.",
  ],
  train: [
    "Iniciar entrenamiento",
    "Se iniciará el entrenamiento LoRA en la GPU del servidor.",
    "LoRA training will start on the server GPU.",
  ],
  verify: [
    "Verificar y publicar",
    "Publicar solo si el candidato supera las comparaciones locales.",
    "Only publish if the candidate passes local checks.",
  ],
  stop: [
    "Detener",
    "Se cerrará la ejecución al terminar el paso actual.",
    "The run will stop after the current step.",
  ],
  reset: ["Restaurar perfil", "Se perderán los cambios sin guardar.", "Unsaved changes will be lost."],
};
async function ask(op) {
  if (op === "train" || op === "cache") {
    await refresh();
    await api("settings", { cfg });
  }
  const [title, es, en] = questions[op];
  let note = help(op === "train" && cfg.full ? t("Se ajustará todo el DiT de Krea 2.", "All Krea 2 DiT weights will be updated.") : t(es, en));
  if (op === "train" && k2()) note += pair("DiT", cfg.dit_file) + pair("GPU", cfg.gpus) +
    pair(t("Disco estimado", "Estimated disk"), num(info.disk_gib) + " GiB");
  if (op === "train")
    note +=
      hint(
        cfg.name +
          " · " +
          info.dataset +
          " · " +
          period(cfg.steps, cfg.epochs) +
          " · " +
          info.steps +
          " " +
          t("Pasos").toLowerCase(),
      ) +
      pair(t("Lote efectivo"), cfg.batch_size * cfg.accumulate) +
      pair(t("Optimizador"), boot.optimizers[cfg.optimizer] + " · " + num(cfg.lr)) +
      (cfg.lr_curve === "exponential" ? pair(t("Curva de LR"), t("Exponencial") + " · " + num(cfg.lr) + " → " + num(cfg.lr_final)) : "") +
      (h3() ? pair("MiniMax H3", h3ModeLabel(cfg.mode)) : pair(vramLabel(), info.vram + " GiB")) +
      pair(fileCountLabel(), info.saves, info.saves ? "" : "warn") +
      (cfg.ema ? pair(t("Copias EMA"), info.saves + " · ema/") : "") +
      hint(info.directory);
  if (op === "train" && cfg.stage_source)
    note += hint(cfg.stage_source) + pair(t("Nueva etapa"), t(cfg.keep_optimizer ? "Optimizador conservado" : "Optimizador nuevo"));
  if (op === "train" && cfg.shift_curve)
    note += pair(t("Curva de Shift"), t(shiftCurves[cfg.shift_curve]) + " · " + shiftRange(cfg));
  if (op === "stop" && !cfg.save_checkpoints)
    note += hint(cfg.full ? t("No podrás reanudar desde este paso. Se conservarán los modelos guardados y el historial.",
      "You cannot resume from this step. Saved models and history will be kept.") :
      t("No podrás reanudar desde este paso. Se conservarán los LoRA ya guardados y el historial."));
  if (op === "cache") note += (h3() ? pair("MiniMax H3", h3ModeLabel(cfg.mode)) : "") + hint(cfg.data + " → " + cfg.cache);
  if (op === "verify") note += hint($("#candidate").value);
  modal(t(title), note, btn(t(title), "start:" + op, "primary"));
}
async function start(op) {
  dialog.close();
  if (op === "stop") return control("stop");
  if (op === "reset") {
    cfg = structuredClone(boot.defaults);
    profile = "";
    dirty = configured = modelsOK = false;
    info = {};
    state.result = "";
    go(0);
    return refresh();
  }
  const result = await api(op, { cfg, confirmed: true, revision: op === "audio" ? jobId : undefined, candidate: $("#candidate")?.value,
    dataset_only: Boolean(h3() && boot.video_rules && op === "review" && !modelsOK) });
  trainingPlan = op === "train" ? info : null;
  state = { job: op, busy: true, progress: [0, 0] };
  jobId = result.revision;
  selectedRun = "";
  points = [];
  logs = [];
  issuePage = 0;
  if (datasetJob(op)) {
    info = {};
    configured = false;
  }
  go(datasetJob(op) ? 1 : 5);
  if (op === "audio") $("#review")?.scrollIntoView({block: "nearest"});
  await poll();
}
async function control(command) {
  await api("control", { command });
  await poll();
}
async function poll() {
  if (polling || !token || page < 0 || !state.busy) return;
  polling = true;
  const revision = jobId;
  try {
    const s = await api("status", { cursor: points.length });
    if (revision !== jobId) return;
    if (s.revision !== jobId) {
      await init();
      return;
    }
    const changed =
      s.points.length ||
      !s.busy ||
      s.pending !== state.pending ||
      s.paused !== state.paused ||
      s.control !== state.control ||
      s.logs.at(-1) !== logs.at(-1);
    points.push(...s.points);
    logs = s.logs;
    if (s.count > points.length) s.busy = true;
    state = s;
    if (s.busy) {
      if (page === 1) review();
      if (page === 5 && changed) {
        if (document.activeElement?.id !== "metric") monitor();
        else if ($(".training-progress")) $(".training-progress").outerHTML = trainingProgress();
      }
      return;
    }
    if (s.result === "cached") cfg.refresh = 0;
    if (s.reviewed) modelsOK = !s.dataset_only;
    await refresh();
    if (s.error) {
      notify(s.error);
      if (!s.reviewed && ["train", "cache"].includes(s.job)) {
        configured = false;
        go(1);
      } else renderPage();
    } else if (datasetJob(s.job)) {
      go(1);
      if (s.job === "audio") $("#review")?.scrollIntoView({block: "nearest"});
    }
    else if (s.job === "cache") go(4);
    else renderPage();
  } finally {
    polling = false;
  }
}
async function act(action, button) {
  const sep = action.indexOf(":"),
    key = sep < 0 ? action : action.slice(0, sep),
    arg = action.slice(sep + 1);
  switch (key) {
    case "addShift": {
      const rows = cfg.shift_stages.slice();
      for (let i = rows.length; i >= 0; i--) {
        const prev = rows[i-1]?.[0] ?? 0, next = rows[i]?.[0] ?? 101;
        if (next - prev > 1) {
          rows.splice(i, 0, [Math.floor((prev + next) / 2), rows[i-1]?.[1] ?? cfg.shift]);
          break;
        }
      }
      return update("shift_stages", rows, true);
    }
    case "removeShift":
      return update("shift_stages", cfg.shift_stages.filter((_, i) => i !== +arg), true);
    case "retry":
      return init();
    case "close":
      return dialog.close();
    case "enter":
      if (arg === modelId) return openTrainer();
      if (!boot.model) return notify(t("Reinicia el servidor al terminar tu trabajo.", "Restart the server after your job finishes."));
      return init(arg);
    case "mobile":
      $("#columns").dataset.view = arg;
      return;
    case "home":
      return catalog();
    case "go":
      if (allowed(+arg)) go(+arg);
      return;
    case "ref5090":
      if (!h3() || !h3Native(cfg) || state.busy || cfg.resume) return;
      cfg = await api("refpreset", { cfg });
      dirty = true;
      configured = false;
      renderPage();
      notify(t("RTX 5090 · Rango y alfa 32 · Lote 1 × 1 · AdamW · LR constante 0,0001 · v3 × 1",
               "RTX 5090 · Rank and alpha 32 · Batch 1 × 1 · AdamW · Constant LR 0.0001 · v3 × 1"));
      return refresh();
    case "official":
      return modal(t("Preset oficial · Ideogram 4.6"),
        help(t("Aplica un plan nuevo de 2500 pasos, rango 256 y lote efectivo 48 (1 × 48). Conserva el dataset y sus resoluciones. Reemplaza los ajustes actuales y desvincula el checkpoint.")),
        btn(t("Aplicar"), "applyOfficial", "primary"));
    case "applyOfficial":
      if (state.busy) return;
      cfg = await api("official", { cfg });
      dialog.close();
      profile = "";
      dirty = true;
      configured = false;
      go(2);
      return refresh();
    case "tab":
      memoryTab = +arg;
      renderPage();
      return;
    case "reload":
      renderPage();
      return refresh();
    case "refreshWeights":
      modelsOK = configured = false;
      return refresh();
    case "open": {
      const list = await api("profiles");
      modal(
        t("Abrir perfil"),
        list.length
          ? '<div class="list">' + list.map((n) => btn(n, "profile:" + n, "", "folder")).join("") + "</div>"
          : help(t("Sin perfiles guardados", "No saved profiles")),
        help("profiles/" + modelId + "/"),
      );
      return;
    }
    case "profile":
      return loadProfile({ name: arg });
    case "save":
      if (profile) return save(profile, true);
    case "saveAs":
      modal(
        t("Guardar perfil"),
        label(t("Nombre del perfil", "Profile name"), `<input id="name" value="${esc(cfg.name)}">`) +
          help("profiles/" + modelId + "/"),
        btn(t("Guardar perfil"), "saveNew", "primary"),
      );
      $("#name").select();
      return;
    case "saveNew":
      if ($("#name").value.trim()) await save($("#name").value.trim(), false);
      return;
    case "browse":
      return browse(arg, cfg[arg] || ".").catch(() => browse(arg, "."));
    case "up":
      return browse(folderKey, folderPath.split("/").slice(0, -1).join("/") || ".");
    case "dir":
      return browse(folderKey, folderPath + "/" + arg);
    case "choose":
      dialog.close();
      update(folderKey, folderPath, true);
      return;
    case "blocks":
      draft = cfg.blocks.slice();
      return blocks();
    case "block":
      if (draft.includes(+arg)) draft = draft.filter((i) => i !== +arg);
      else draft.push(+arg);
      button.classList.toggle("active");
      return;
    case "all":
      draft = Array.from({ length: blockCount() }, (_, i) => i);
      return blocks();
    case "none":
      draft = [];
      return blocks();
    case "applyBlocks":
      dialog.close();
      update(
        "blocks",
        draft.sort((a, b) => a - b),
        true,
      );
      return;
    case "clearResume":
      if (stagesAvailable()) Object.assign(cfg, { stage_source: "", keep_optimizer: false });
      update("resume", "", true);
      return;
    case "models": {
      const selection = JSON.stringify(cfg);
      modelsOK = false;
      renderSummary();
      await api("models", { cfg });
      if (selection === JSON.stringify(cfg) && page === 0) {
        modelsOK = true;
        go(1);
      }
      return;
    }
    case "audio":
    case "review":
    case "inspect":
      return start(key);
    case "issues":
      issuePage += +arg;
      return issues();
    case "settings":
      await api("settings", { cfg });
      configured = true;
      go(3);
      return;
    case "ask":
      return ask(arg);
    case "start":
      return start(arg);
    case "control":
      return control(arg);
    case "reset":
      return ask("reset");
    case "pickLora": {
      const files = await api("loras");
      return modal(t("Nueva etapa desde LoRA"),
        files.length ? help(t("El LoRA solo contiene pesos. Revisa el adaptador de entrenamiento antes de continuar.")) +
          label("LoRA", '<select id="stageFile">' + opts(files.map((f) => [f, f]), files[0]) + '</select>') :
          help(t("No hay archivos LoRA en output.")),
        files.length ? btn(t("Nueva etapa"), "useLora", "primary") : "");
    }
    case "useLora":
      return loadProfile({ file: $("#stageFile").value }, true);
    case "stage":
      return loadProfile({ run: runs[+arg].name, stage: $("#cp" + arg).value }, true);
    case "copy":
    case "resume":
      return loadProfile({ run: runs[+arg].name, resume: key === "resume" ? $("#cp" + arg).value : "" }, true);
    case "metrics": {
      const name = runs[+arg].name;
      const historical = await api("metrics", { name });
      selectedRun = name;
      points = historical;
      logs = [];
      go(5);
      return;
    }
    case "files": {
      const list = await api("files", { cfg });
      modal(
        t("Salida"),
        hint(info.directory) + "<pre>" + esc(list.join("\n") || t("Sin archivos", "No files")) + "</pre>",
      );
      return;
    }
  }
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-action]");
  if (b && !b.disabled) run(act(b.dataset.action, b));
});
window.addEventListener("resize", () => {
  plot($("#preview canvas"), info.curve || []);
  if ($("#shiftPreview")) drawShiftPreview();
  if ($("#noiseBins")) drawNoise();
  plot(
    $("#monitor canvas"),
    points.map((p) => p[metric]),
  );
});
setInterval(() => run(poll()), 900);
setInterval(() => hardware().catch(() => {}), 4000);
run(init());
