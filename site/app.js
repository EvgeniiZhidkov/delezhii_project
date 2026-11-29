"use strict";

const metrics = {
  prop_alpha: { label: "PROP", name: "Пропорциональная доля" },
  ef_alpha: { label: "EF", name: "Отсутствие зависти" },
  ef1_alpha: { label: "EF1", name: "Приближение к EF1" },
  po_alpha: { label: "PO", name: "Приближение к Парето-оптимальности", efficiency: true },
  sw_ratio: { label: "SW", name: "Суммарная эффективность", efficiency: true },
  mms_alpha: { label: "MMS", name: "Гарантированная доля" },
  efx_alpha: { label: "EFX", name: "Приближение к EFX+" },
  sd_ef1: { label: "SD-EF1", name: "Доля выполнения SD-EF1" },
  nw_ratio: { label: "MNW", name: "Благосостояние по Нэшу", efficiency: true },
};
const paperAxes = ["prop_alpha", "ef_alpha", "ef1_alpha", "po_alpha", "sw_ratio", "mms_alpha"];
const extendedAxes = ["prop_alpha", "ef_alpha", "ef1_alpha", "efx_alpha", "sd_ef1",
  "po_alpha", "sw_ratio", "nw_ratio", "mms_alpha"];
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const rateLabel = value => value === null ? "н/д" : percent.format(value);
const get = id => document.getElementById(id);
const group = get("group");
const size = get("size");
const runSelect = get("run");
const refresh = get("refresh");
const syncStatus = get("sync-status");
const folderInput = get("local-folder");
const openFolder = get("open-folder");
const folderStatus = get("folder-status");
const kinds = { goods: "Блага", chores: "Обязанности" };
const kindControls = [...document.querySelectorAll('input[name="kind"]')];
const rate = get("rate");
const promptChoice = get("prompt-choice");
const rateDescriptions = {
  ef1: "Доля дележей, в которых зависть исчезает после одного удаления. Например, 80% означает, что проверку прошли 8 дележей из 10.",
  sd_ef1: "Доля дележей, которые проходят EF1 при любых оценках, сохраняющих порядок предпочтений участников.",
  efx: {
    goods: "Доля дележей, в которых зависть исчезает после удаления любого чужого блага с положительной оценкой.",
    chores: "Доля дележей, в которых зависть исчезает после удаления любой своей обязанности с положительной стоимостью.",
  },
  po: "Доля дележей, для которых нельзя улучшить результат одного участника без ухудшения результата другого.",
};
const settings = new WeakMap();
const observer = new ResizeObserver(entries => {
  for (const { target } of entries) drawRadar(target);
});

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

const algorithmDescriptions = {
  "Round-Robin": {
    goods: "Участники ходят по кругу. На своём ходу каждый берёт самое ценное для себя из оставшихся благ.",
    chores: "Участники ходят по кругу. На своём ходу каждый берёт наименее затратную для себя из оставшихся обязанностей.",
  },
  MaxSW: {
    goods: "Каждое благо получает участник, который оценил его выше всех после нормировки оценок. Это максимизирует общую полезность.",
  },
  MinSW: {
    chores: "Каждую обязанность получает участник, у которого её нормированная стоимость минимальна. Это минимизирует общие затраты.",
  },
  "MNW (exact)": {
    goods: "Перебирает дележи благ и выбирает тот, где произведение полезностей участников максимально.",
  },
  "EF1-opt (exact)": {
    goods: "Перебирает все дележи и минимизирует самый большой остаток зависти после удаления одного чужого блага. Из дележей с таким остатком выбирает самый полезный в сумме.",
    chores: "Перебирает все дележи и минимизирует самый большой остаток зависти после удаления одной своей обязанности. Из дележей с таким остатком выбирает самый дешёвый в сумме.",
  },
};

function algorithmButton(method, kind, { icon = false } = {}) {
  const aliases = {
    "Точный ориентир": "EF1-opt (exact)",
    "Эвристика": kind === "goods" ? "Round-Robin" : "MinSW",
  };
  const name = Object.hasOwn(aliases, method) ? aliases[method] : method;
  const description = Object.hasOwn(algorithmDescriptions, name) && algorithmDescriptions[name][kind];
  if (!description) return null;
  const button = element("button", icon ? "?" : method, icon ? "series-info" : "algorithm-name");
  button.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  if (icon) button.setAttribute("aria-label", "Об алгоритме " + method);
  button.addEventListener("click", () => {
    get("algorithm-info-title").textContent = name;
    get("algorithm-info-kind").textContent = kinds[kind];
    get("algorithm-info-text").textContent = description;
    get("algorithm-dialog").showModal();
  });
  return button;
}

function methodTitle(entry, kind) {
  return (!entry.is_model && algorithmButton(entry.method, kind)) || element("span", entry.label);
}

function showRateDescription(kind) {
  const description = rateDescriptions[rate.value];
  get("rate-description").textContent = typeof description === "string" ? description : description?.[kind] || "";
}

function drawRadar(canvas) {
  const { axes, values } = settings.get(canvas);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const x = width / 2;
  const y = height / 2;
  const r = Math.min(width / 2 - 54, height / 2 - 43);
  if (r <= 0) return;
  const step = 2 * Math.PI / axes.length;
  const angle = index => -Math.PI / 2 - step / 2 + step * index;
  const point = (index, fraction = 1, offset = 0) => [
    x + Math.cos(angle(index)) * (r * fraction + offset),
    y + Math.sin(angle(index)) * (r * fraction + offset),
  ];

  axes.forEach((key, i) => {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.arc(x, y, r, angle(i) - step * 0.45, angle(i) + step * 0.45);
    ctx.closePath();
    ctx.fillStyle = values[key] === null ? "#e7ebe6" : metrics[key].efficiency ? "#f3c69f" : "#c6e2bb";
    ctx.fill();
  });

  ctx.strokeStyle = "#68817476";
  ctx.lineWidth = 0.75;
  ctx.setLineDash([2, 3]);
  for (const tick of [0.2, 0.4, 0.6, 0.8, 1]) {
    ctx.beginPath();
    ctx.arc(x, y, r * tick, 0, 2 * Math.PI);
    ctx.stroke();
  }
  axes.forEach((_, i) => {
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(...point(i));
    ctx.stroke();
  });
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.strokeStyle = "#789085";
  ctx.stroke();

  const missing = axes.findIndex(key => values[key] === null);
  const points = [];
  ctx.beginPath();
  let shouldConnect = false;
  for (let offset = 0; offset < axes.length; offset++) {
    const i = (missing + 1 + offset) % axes.length;
    const key = axes[i];
    const value = values[key];
    if (value === null) {
      shouldConnect = false;
      continue;
    }
    const [px, py] = point(i, Math.min(1, Math.max(0, value)));
    if (shouldConnect) ctx.lineTo(px, py);
    else ctx.moveTo(px, py);
    shouldConnect = true;
    points.push({ x: px, y: py, key });
  }
  if (missing === -1) {
    ctx.closePath();
    ctx.fillStyle = "#1b4e3412";
    ctx.fill();
  }
  ctx.strokeStyle = "#173d2b";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = "#173d2b";
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.7, 0, 2 * Math.PI);
    ctx.fill();
  }
  settings.get(canvas).points = points;

  ctx.textBaseline = "middle";
  axes.forEach((key, i) => {
    const [tx, ty] = point(i, 1, 13);
    const side = Math.cos(angle(i));
    ctx.textAlign = side < -0.22 ? "right" : side > 0.22 ? "left" : "center";
    ctx.font = "650 10.5px system-ui, sans-serif";
    ctx.fillStyle = "#1d3c2b";
    ctx.fillText(metrics[key].label, tx, ty - 5);
    ctx.font = "10.5px system-ui, sans-serif";
    ctx.fillStyle = "#405b4e";
    ctx.fillText(rateLabel(values[key]), tx, ty + 8);
  });
}

function radar(entry, axes, kind) {
  const card = element("article", undefined, entry.is_model ? "radar-card model" : "radar-card");
  const canvas = element("canvas");
  const tip = element("div", undefined, "chart-tip");
  tip.hidden = true;
  canvas.setAttribute("role", "img");
  const labels = axes.map(key => metrics[key].label + " " + rateLabel(entry.values[key]));
  canvas.setAttribute("aria-label", entry.label + ". " + labels.join(", "));
  settings.set(canvas, { axes, values: entry.values, points: [] });
  canvas.addEventListener("pointermove", event => {
    const area = canvas.getBoundingClientRect();
    const p = settings.get(canvas).points.find(({ x, y }) =>
      Math.hypot(event.clientX - area.left - x, event.clientY - area.top - y) < 11);
    tip.hidden = !p;
    if (p) tip.textContent = metrics[p.key].name + " · " + rateLabel(entry.values[p.key]);
  });
  canvas.addEventListener("pointerleave", () => { tip.hidden = true; });
  const title = element("h3");
  title.append(methodTitle(entry, kind));
  card.append(title, canvas, tip);
  return card;
}

function bars(entries, kind) {
  return entries.map(entry => {
    const value = entry.values[rate.value];
    const row = element("div");
    const header = element("div", undefined, "bar-head");
    header.append(methodTitle(entry, kind), element("strong", rateLabel(value)));
    const track = element("div", undefined, "track");
    track.setAttribute("aria-hidden", "true");
    const fill = element("span", undefined, entry.is_model ? "bar-fill model" : "bar-fill");
    fill.style.width = Math.min(100, Math.max(0, value * 100)) + "%";
    track.append(fill);
    row.append(header, track);
    return row;
  });
}

function table(entries, kind) {
  return entries.map(entry => {
    const row = element("tr", undefined, entry.is_model ? "model" : undefined);
    const method = element("th");
    method.scope = "row";
    method.append(methodTitle(entry, kind));
    const cells = ["ef1", "sd_ef1", "efx"].map(key => element("td", rateLabel(entry.values[key])));
    const total = entry.values.total === null ? "н/д" : number.format(entry.values.total);
    row.append(method, ...cells, element("td", total));
    return row;
  });
}

function downloadLink(path, label, filename) {
  const link = element("a", label);
  link.href = path;
  if (path.startsWith("https://")) {
    link.target = "_blank";
    link.rel = "noopener";
  } else {
    link.download = filename;
  }
  return link;
}

const repository = "EvgeniiZhidkov/delezhii_project";
const api = "https://api.github.com/repos/" + repository;
const pilotRun = "runs/3x6_5matrices_gpt-6.1-sol_4prompts";
const scalingRun = "runs/10sizes-3x6-to-10x50_1000matrices_algorithms";
const fileTypes = /^((?:public_)?results\.csv|manifest\.json|model_details\.json|summary\.csv|radar_summary\.csv|bootstrap\.csv|(?:paper|extended)_radar_[12]\.pdf|scaling_summary\.csv|scaling_(?:paper|n|m)_(?:goods|chores)\.png|no_efx_chores\.csv)$/;
const groupLabels = {
  paper: "Похожие предпочтения (paper)",
  uniform: "Независимые оценки (uniform)",
  "r=2": "Оценки 1 и 2",
  "r=5": "Оценки 1 и 5",
  "r=10": "Оценки 1 и 10",
  no_ef: "Зависть неизбежна (no_ef)",
  no_efx: "EFX+ недостижима (no_efx)",
};
const fields = [...Object.keys(metrics), "ef1", "efx", "po", "total"];
const compareNames = new Intl.Collator("ru", { numeric: true }).compare;
const catalogueFile = document.currentScript.dataset.results || "data.json";
const reportFiles = [
  ["scaling_summary.csv", "Масштабирование · CSV"],
  ["no_efx_chores.csv", "Без EFX · CSV"],
];
const encodePath = path => path.split("/").map(encodeURIComponent).join("/");
const scoresFile = files => files["results.csv"] ? "results.csv" : "public_results.csv";

const plural = new Intl.PluralRules("ru");

function quantity(count, one, few, many) {
  const category = plural.select(count);
  return number.format(count) + " " + (category === "one" ? one : category === "few" ? few : many);
}

function runTitle(id) {
  const names = {
    [pilotRun]: "Пилот · 5 матриц 3×6 · gpt-6.1-sol · 4 промпта",
    [scalingRun]: "Алгоритмы · 1 000 матриц · 10 размеров",
    "runs/3sizes-4x13-to-10x31_3matrices_no-efx_algorithms": "Алгоритмы · 3 контрпримера без EFX+",
    "runs/legacy_3x6_reports/algorithms_3x6_n20": "Архивный отчёт · алгоритмы · 3×6",
    "runs/legacy_3x6_reports/model_gpt-6.1-sol": "Архивный отчёт · gpt-6.1-sol · 3×6",
    "runs/legacy_3x6_100matrices_algorithms": "Архив · алгоритмы · 100 матриц 3×6",
    "runs/legacy_3x6_25matrices_gpt-6.1-sol": "Архив · gpt-6.1-sol · 25 матриц 3×6",
  };
  if (Object.hasOwn(names, id)) return names[id];
  const folder = id.split("/").at(-1);
  if (folder === "scaling_no_ef") return "Сводка по размерам · матрицы без EF";
  const match = /^e1_([^_]+)_(\d+)matri(?:x|ces)_(.+)_(\d{4})(\d{2})(\d{2})T\d{6}_([a-f\d]+)$/.exec(folder);
  if (!match) return folder.replaceAll("_", " · ");
  const [, shape, count, tags, , month, day, key] = match;
  const sizes = /^(\d+)sizes-/.exec(shape);
  const size = sizes ? quantity(Number(sizes[1]), "размер", "размера", "размеров") : shape.replace("x", "×");
  const descriptors = tags.split("_");
  const mode = descriptors.includes("algorithms") ? "Алгоритмы"
    : descriptors.find(tag => /^(gpt|claude|gemini)-/i.test(tag)) || "Модель";
  const special = descriptors.includes("no-efx") ? " · без EFX+" : descriptors.includes("no-ef") ? " · без EF" : "";
  return [mode, quantity(Number(count), "матрица", "матрицы", "матриц"), size + special,
    day + "." + month + " · " + key.slice(0, 4)].join(" · ");
}

function catalog(blobs, fileURL = ({ path }) => encodePath(path)) {
  const folders = new Map();
  for (const blob of blobs) {
    const { path, sha } = blob;
    const match = /^runs\/(.+)\/([^/]+)$/.exec(path);
    if (!match) continue;
    const [, , filename] = match;
    if (!fileTypes.test(filename)) continue;
    const id = path.slice(0, -filename.length - 1);
    if (!folders.has(id)) folders.set(id, { id, label: runTitle(id), files: {}, versions: [] });
    const folder = folders.get(id);
    folder.files[filename] = blob;
    folder.versions.push(sha ? path + ":" + sha : path);
  }
  return [...folders.values()].filter(({ files }) =>
    files[scoresFile(files)] || files["scaling_summary.csv"] || files["no_efx_chores.csv"])
    .map(({ files, versions, ...folder }) => ({
      ...folder,
      files: Object.fromEntries(Object.entries(files).map(([name, blob]) => [name, fileURL(blob)])),
      version: versions.sort().join("\n"),
    }))
    .sort((a, b) => Number(Boolean(b.files[scoresFile(b.files)])) - Number(Boolean(a.files[scoresFile(a.files)]))
      || compareNames(a.label, b.label));
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response;
}

function parseCsv(csv) {
  const rows = [];
  let row = [];
  let value = "";
  for (const [token, quoted, plain] of csv.replace(/^\uFEFF/, "").matchAll(/"((?:[^"]|"")*)"|([^",\r\n]+)|\r\n|[,\r\n]/g)) {
    if (token === ",") {
      row.push(value);
      value = "";
    } else if (token[0] === "\r" || token[0] === "\n") {
      if (row.length || value !== "") rows.push([...row, value]);
      row = [];
      value = "";
    } else {
      value = quoted === undefined ? plain : quoted.replaceAll('""', '"');
    }
  }
  if (row.length || value !== "") rows.push([...row, value]);
  const headers = rows.shift() || [];
  return rows.map(row => Object.fromEntries(headers.map((header, i) => [header, row[i] ?? ""])));
}

async function fetchCsv(url) {
  return parseCsv(await (await request(url)).text());
}

function optionalJson(url) {
  return url ? request(url).then(response => response.json()).catch(() => null) : null;
}

function numeric(value) {
  if (value === "True") return 1;
  if (value === "False") return 0;
  if (value === "" || value == null) return null;
  const result = Number(value);
  return Number.isFinite(result) ? result : null;
}

function average(rows, key) {
  let sum = 0;
  let count = 0;
  for (const row of rows) {
    const value = numeric(row[key]);
    if (value === null) continue;
    sum += value;
    count++;
  }
  return count ? sum / count : null;
}

function groupBy(rows, key) {
  const groups = new Map();
  for (const row of rows) {
    const value = key(row);
    if (!groups.has(value)) groups.set(value, []);
    groups.get(value).push(row);
  }
  return groups;
}

const averages = rows => Object.fromEntries(fields.map(key => [key, average(rows, key)]));
const instanceKey = row => JSON.stringify([row.group, row.base_id]);

function scalingCounts(rows) {
  return new Map([...groupBy(rows, row => row.setting)].map(([setting, scores]) => [
    setting, Math.max(...scores.map(row => numeric(row.n_expected) ?? 0)),
  ]));
}

function showOverview(rows, scaling, noEfx) {
  let counts;
  if (rows?.length) {
    counts = new Map([...groupBy(rows, row => row.setting)].map(([setting, scores]) => [
      setting, new Set(scores.map(instanceKey)).size,
    ]));
  } else if (scaling?.length) {
    counts = scalingCounts(scaling);
  } else {
    counts = new Map(noEfx.map(row => [row.setting, 1]));
  }
  const total = [...counts.values()].reduce((sum, count) => sum + count, 0);
  const modelRows = (rows || []).filter(row => row.source === "model");
  const promptCount = new Set(modelRows.map(row => row.prompt_variant).filter(Boolean)).size;
  get("intro-size-label").textContent = counts.size === 1 ? "Участники × позиции" : "Размеров задач";
  get("intro-size").textContent = counts.size === 1
    ? counts.keys().next().value.replace("×", " × ") : number.format(counts.size);
  get("intro-count").textContent = number.format(total);
  get("intro-answers").textContent = number.format(modelRows.length);
  get("intro-variants").textContent = number.format(promptCount);
  get("intro-model").hidden = !modelRows.length;
  get("intro-prompts").hidden = !promptCount;
  get("intro-stats").hidden = false;
}

function modelMetadata(manifest, details) {
  const models = Array.isArray(manifest?.config?.models) ? manifest.config.models : [];
  return {
    modelNames: new Map(Object.entries(details?.model_names ?? {})),
    configuredModels: new Map(models.map(model => [model.label, model.model])),
    prompts: Array.isArray(details?.prompts) ? details.prompts : [],
  };
}

function modelName(method, data = activeData) {
  const alias = method.split(" · ")[0];
  return data.modelNames.get(method) || data.configuredModels.get(alias);
}

function modelLabel(method, data = activeData) {
  const [, ...variants] = method.split(" · ");
  return [modelName(method, data) || "Название модели неизвестно", ...variants].join(" · ");
}

async function loadScalingRows(run) {
  const [rows, manifest, details] = await Promise.all([
    fetchCsv(run.files["scaling_summary.csv"]),
    optionalJson(run.files["manifest.json"]),
    optionalJson(run.files["model_details.json"]),
  ]);
  const data = modelMetadata(manifest, details);
  return rows.map(row => modelName(row.method, data)
    ? { ...row, method: modelLabel(row.method, data) } : row);
}

function summarize(rows) {
  return [...groupBy(rows, row => row.method)].map(([method, scores]) => {
    const instances = [...groupBy(scores, instanceKey).values()].map(repeats =>
      ({ ...averages(repeats), base_id: repeats[0].base_id }));
    // Match radar_table: average repeats, then groups sharing a base, then bases.
    const bases = [...groupBy(instances, row => row.base_id).values()].map(averages);
    const values = Object.fromEntries(fields.map(key =>
      [key, average(Object.hasOwn(metrics, key) ? bases : instances, key)]));
    const isModel = scores[0].source === "model";
    const label = isModel ? modelLabel(method) : method;
    return { method, label, is_model: isModel, values };
  });
}

function fillSelect(control, options, preferred = control.value) {
  control.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  if (options.some(([value]) => value === preferred)) control.value = preferred;
}

let remoteRuns = [];
let localRuns = [];
let activeRun;
let activeData;
let visible = {};
let visibleKind;
let promptExamples = new Map();
let loadId = 0;
let revision;
let syncing = false;

function updateFilters() {
  const rows = activeData.rows;
  for (const input of kindControls) input.disabled = !rows.some(row => row.kind === input.value);
  let kind = kindControls.find(input => input.checked && !input.disabled);
  if (!kind) {
    kind = kindControls.find(input => !input.disabled);
    kind.checked = true;
  }
  const domain = rows.filter(row => row.kind === kind.value);
  const sizes = [...new Set(domain.map(row => row.setting))].sort(compareNames);
  fillSelect(size, sizes.map(value => [value, value]));
  const bySize = domain.filter(row => row.setting === size.value);
  const groups = [...new Set(bySize.map(row => row.group))];
  fillSelect(group, [["", "Все группы оценок"], ...groups.map(key => [key, groupLabels[key] || key])]);
  get("size-field").hidden = sizes.length === 1;
  get("group-field").hidden = groups.length === 1;
  return bySize.filter(row => !group.value || row.group === group.value);
}

function renderMethodGroup(name, entries, axes, kind) {
  get(name + "-results").hidden = !entries.length;
  const plots = get(name + "-plots");
  if (!entries.length) {
    plots.replaceChildren();
    return;
  }
  const radarDetails = element("details", undefined, "radar-details");
  radarDetails.open = Array.from(plots.children).some(node => node.className === "radar-details" && node.open);
  const radars = element("div", undefined, "radar-grid");
  const cards = entries.map(entry => radar(entry, axes, kind));
  radars.append(...cards);
  const legend = element("div", undefined, "legend");
  for (const [type, label] of [["fairness", "Справедливость"], ["efficiency", "Эффективность"]]) {
    const item = element("span");
    item.append(element("i", undefined, type), element("span", label));
    legend.append(item);
  }
  radarDetails.append(
    element("summary", "Радар · все показатели"), legend,
    element("p", "Каждая ось — отдельный показатель. Чем ближе точка к краю, тем выше оценка.", "chart-note"),
    radars,
  );
  const details = element("div", undefined, "detail-grid");
  const barPanel = element("section", undefined, "panel");
  const barRows = element("div", undefined, "bars");
  barRows.id = name + "-bars";
  barRows.append(...bars(entries, kind));
  barPanel.append(element("h3", "Сколько дележей прошло проверку"), barRows);
  const scorePanel = element("section", undefined, "panel");
  const scroll = element("div", undefined, "table-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", "Точные показатели");
  const scores = element("table");
  const header = scores.createTHead().insertRow();
  for (const label of [name === "model" ? "Модель · промпт" : "Метод",
    "EF1", "SD-EF1", "EFX+", kind === "goods" ? "Польза" : "Стоимость"]) {
    const cell = element("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  scores.createTBody().append(...table(entries, kind));
  scroll.append(scores);
  scorePanel.append(element("h3", "Точные показатели"), scroll);
  details.append(barPanel, scorePanel);
  plots.replaceChildren(details, radarDetails);
  radars.querySelectorAll("canvas").forEach(canvas => observer.observe(canvas));
}

function showPrompt() {
  const prompt = promptExamples.get(promptChoice.value);
  get("prompt-caption").textContent = prompt
    ? [prompt.setting, groupLabels[prompt.group] || prompt.group, "base_id = " + prompt.base_id].join(" · ")
    : "";
  get("prompt-text").textContent = prompt?.text || "";
}

function renderPrompts(kind, entries) {
  const methods = new Set(entries.map(entry => entry.method));
  promptExamples = new Map();
  for (const example of activeData.prompts) {
    if (example.kind !== kind || example.setting !== size.value || !methods.has(example.method)) continue;
    if (group.value && example.group !== group.value) continue;
    if (!promptExamples.has(example.method)) promptExamples.set(example.method, example);
  }
  get("model-prompts").hidden = !promptExamples.size;
  get("prompt-control").hidden = promptExamples.size < 2;
  fillSelect(promptChoice, entries.filter(entry => promptExamples.has(entry.method))
    .map(entry => [entry.method, entry.label]));
  showPrompt();
}

function renderInteractive() {
  if (!activeData?.rows) return;
  const { files } = activeRun;
  const rows = updateFilters();
  const kind = rows[0].kind;
  visibleKind = kind;
  const count = new Set(rows.map(instanceKey)).size;
  const answers = rows.filter(row => row.source === "model").length;
  const [agents, items] = size.value.split("×").map(Number);
  const dimensions = Number.isFinite(agents) && Number.isFinite(items)
    ? quantity(agents, "участник", "участника", "участников") + " · " +
      quantity(items, "позиция", "позиции", "позиций")
    : size.value;
  get("selection").textContent = "Матриц на графиках — " + number.format(count) + " · " + dimensions
    + (answers ? " · Ответов модели — " + number.format(answers) : "");
  showRateDescription(kind);
  const axes = get("extended").checked ? extendedAxes : paperAxes;
  const entries = summarize(rows);
  const hasReference = entries.some(entry => entry.method === "EF1-opt (exact)");
  get("reference").parentElement.hidden = !hasReference;
  const shown = entries.filter(entry => get("reference").checked || entry.method !== "EF1-opt (exact)" || entries.length === 1);
  visible = {
    model: shown.filter(entry => entry.is_model),
    algorithm: shown.filter(entry => !entry.is_model),
  };
  observer.disconnect();
  renderPrompts(kind, visible.model);
  for (const [name, methods] of Object.entries(visible)) renderMethodGroup(name, methods, axes, kind);
  const scheme = get("extended").checked ? "extended" : "paper";
  const pdf = scheme + "_radar_" + (kind === "goods" ? 1 : 2) + ".pdf";
  const fullView = !group.value && new Set(activeData.rows.map(row => row.setting)).size === 1;
  showDownloads(files, [
    ...(fullView ? [[pdf, "График · PDF"]] : []),
    [scoresFile(files), "Результаты · CSV"],
    ["summary.csv", "Группы · CSV"],
    ["radar_summary.csv", "Оси радара · CSV"],
    ["bootstrap.csv", "Интервалы · CSV"],
    ...reportFiles,
  ]);
}

function showDownloads(files, items) {
  get("downloads").replaceChildren(...items
    .filter(([name]) => files[name])
    .map(([name, label]) => downloadLink(files[name], label, name)));
}

function figures(files, variants) {
  const grid = element("div", undefined, "scaling-charts");
  for (const [variant, kind, label] of variants) {
    const url = files["scaling_" + variant + "_" + kind + ".png"];
    if (!url) continue;
    const link = element("a");
    link.href = url;
    const image = element("img");
    image.src = url;
    image.alt = kinds[kind] + " · " + label;
    image.loading = "lazy";
    link.append(image);
    grid.append(link);
  }
  return grid;
}

function appendScalingFigures(container, files) {
  const paper = figures(files, Object.keys(kinds).map(kind => ["paper", kind, "Зависимость от n и m"]));
  if (paper.childElementCount) container.append(paper);
  for (const [kind, label] of Object.entries(kinds)) {
    const grid = figures(files, [["n", kind, "Зависимость от n"], ["m", kind, "Зависимость от m"]]);
    if (!grid.childElementCount) continue;
    const details = element("details", undefined, "report-details");
    details.append(element("summary", label + " · все размеры"), grid);
    container.append(details);
  }
}

function showScalingOverview() {
  const container = get("scaling-overview");
  const run = [...remoteRuns, ...localRuns].find(({ id, files }) =>
    (id === scalingRun || id === "local:" + scalingRun) && files["scaling_paper_goods.png"]);
  get("scaling-static").hidden = !run;
  if (!run) {
    container.replaceChildren();
    return;
  }
  container.replaceChildren(element("p", "1 000 матриц · 10 размеров · Слева меняется n при m = 15, справа — m при n = 5.", "chart-note"));
  appendScalingFigures(container, run.files);
  if (run.files["scaling_summary.csv"]) {
    const downloads = element("div", undefined, "downloads");
    downloads.append(downloadLink(run.files["scaling_summary.csv"], "Масштабирование · CSV", "scaling_summary.csv"));
    container.append(downloads);
  }
}

function scalingTable(rows) {
  const scroll = element("div", undefined, "table-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("aria-label", "Сводка по размерам");
  const data = element("table");
  const head = data.createTHead().insertRow();
  for (const label of ["Размер", "Режим", "Метод", "Метрика", "Среднее", "Матриц"]) {
    const cell = element("th", label);
    cell.scope = "col";
    head.append(cell);
  }
  const body = data.createTBody();
  for (const row of rows) {
    const metric = metrics[row.metric]?.label || row.metric;
    const method = modelName(row.method) ? modelLabel(row.method) : row.method;
    const methodCell = element("td");
    methodCell.append(algorithmButton(method, row.kind) || element("span", method));
    const cells = [metric,
      rateLabel(numeric(row.mean)), number.format(numeric(row.n_expected) ?? 0)];
    body.insertRow().append(element("td", row.setting), element("td", kinds[row.kind]),
      methodCell, ...cells.map(value => element("td", value)));
  }
  scroll.append(data);
  return scroll;
}

function renderReports({ scaling, noEfx }, files, hasResults) {
  const report = get("report");
  report.hidden = !scaling?.length && !noEfx?.length;
  report.replaceChildren();
  if (scaling?.length) {
    const sizes = scalingCounts(scaling);
    const count = [...sizes.values()].reduce((sum, count) => sum + count, 0);
    report.append(element("h2", "Масштабирование по n и m"));
    const stats = (count ? number.format(count) + " матриц · " : "") + sizes.size + " размеров";
    report.append(element("p", stats, "chart-note"));
    const runId = activeRun.id;
    if ([...groupBy(scaling, row => row.kind).values()].some(rows =>
      scalingSlices(rows, "n_agents", "n_items").size || scalingSlices(rows, "n_items", "n_agents").size)) {
      const link = element("a", "Интерактивные графики по n и m ↓", "chart-note");
      link.href = "#scaling";
      link.addEventListener("click", () => scalingExplorer.selectRun(runId));
      report.append(link);
    }
    if (runId !== scalingRun && runId !== "local:" + scalingRun) {
      if (Object.keys(files).some(name => name.endsWith(".png"))) {
        appendScalingFigures(report, files);
      } else {
        const details = element("details", undefined, "report-details");
        details.open = !hasResults;
        details.append(element("summary", "Сводка по размерам"), scalingTable(scaling));
        report.append(details);
      }
    }
  }
  if (noEfx?.length) {
    report.append(element("h2", "Обязанности без EFX"));
    report.append(element("p", "Матриц — " + new Set(noEfx.map(row => row.setting)).size, "chart-note"));
    const scroll = element("div", undefined, "table-scroll");
    scroll.tabIndex = 0;
    scroll.setAttribute("aria-label", "Результаты на матрицах без EFX");
    const data = element("table");
    const head = data.createTHead().insertRow();
    for (const label of ["Размер", "Метод", "EF1", "SD-EF1", "EFX+", "Приближение к EFX+", "SW"]) {
      const cell = element("th", label);
      cell.scope = "col";
      head.append(cell);
    }
    const body = data.createTBody();
    for (const row of noEfx) {
      const method = element("td");
      method.append(algorithmButton(row.method, "chores") || element("span", row.method));
      body.insertRow().append(element("td", row.setting), method,
        ...["ef1", "sd_ef1", "efx", "efx_alpha", "sw_ratio"].map(key => element("td", rateLabel(numeric(row[key])))));
    }
    scroll.append(data);
    report.append(scroll);
  }
  if (!hasResults) {
    showDownloads(files, reportFiles);
  }
}

async function selectRun() {
  const run = [...localRuns, ...remoteRuns].find(run => run.id === runSelect.value);
  if (run && activeRun?.id === run.id && activeRun.version === run.version) return;
  const id = ++loadId;
  activeRun = run;
  activeData = null;
  get("filters").hidden = true;
  get("interactive").hidden = true;
  get("report").hidden = true;
  get("intro-stats").hidden = true;
  get("downloads").replaceChildren();
  observer.disconnect();
  get("selection").textContent = run ? "Загрузка результатов…" : "Опубликованных прогонов пока нет.";
  const folder = get("run-folder");
  folder.hidden = !run;
  folder.textContent = run ? run.id.replace(/^local:/, "") : "";
  if (!run) return;

  const { files } = run;
  const csv = key => files[key] ? fetchCsv(files[key]) : null;
  try {
    const [rows, manifest, modelDetails, scaling, noEfx] = await Promise.all([
      csv(scoresFile(files)),
      optionalJson(files["manifest.json"]),
      optionalJson(files["model_details.json"]),
      csv("scaling_summary.csv"),
      csv("no_efx_chores.csv"),
    ]);
    if (id !== loadId) return;
    const scores = rows?.filter(row => row.setting && row.method && Object.hasOwn(kinds, row.kind));
    if (!scores?.length && !scaling?.length && !noEfx?.length) throw new Error("Empty run");
    activeData = {
      rows: scores?.length ? scores : null,
      ...modelMetadata(manifest, modelDetails),
    };
    get("selection").textContent = "";
    get("filters").hidden = !activeData.rows;
    get("interactive").hidden = !activeData.rows;
    showOverview(scores, scaling, noEfx);
    renderInteractive();
    renderReports({ scaling, noEfx }, files, Boolean(activeData.rows));
  } catch {
    if (id !== loadId) return;
    activeRun = undefined;
    get("selection").textContent = "Не удалось загрузить результаты прогона.";
  }
}

function showRuns(preferred = runSelect.value) {
  const groups = [];
  const byType = groupBy(remoteRuns, run => {
    if (run.files["model_details.json"]) return "С моделью";
    if (/(?:^|[/_])algorithms(?:[_/]|$)/.test(run.id)) return "Алгоритмы";
    return "Другие прогоны";
  });
  const sources = [["С компьютера", localRuns], ...["С моделью", "Алгоритмы", "Другие прогоны"]
    .map(type => ["GitHub · " + type, byType.get(type) || []])];
  for (const [label, runs] of sources) {
    if (!runs.length) continue;
    const options = element("optgroup");
    options.label = label + " · " + runs.length;
    options.append(...runs.map(run => new Option(run.label, run.id)));
    groups.push(options);
  }
  runSelect.replaceChildren(...(groups.length ? groups : [new Option("Нет прогонов", "")]));
  const ids = new Set([...localRuns, ...remoteRuns].map(run => run.id));
  if (ids.has(preferred)) runSelect.value = preferred;
  else if (ids.has(pilotRun)) runSelect.value = pilotRun;
  runSelect.disabled = !groups.length;
  scalingExplorer.setRuns([...remoteRuns, ...localRuns]);
  showScalingOverview();
  selectRun();
}

function openLocalRuns() {
  const blobs = [...folderInput.files].filter(file => fileTypes.test(file.name)).map(file => {
    const relative = file.webkitRelativePath;
    return { path: relative.startsWith("runs/") ? relative : "runs/" + relative, file };
  });
  folderInput.value = "";
  const list = catalog(blobs, ({ file }) => URL.createObjectURL(file)).map(run => ({
    ...run,
    id: "local:" + run.id,
    version: Object.values(run.files)[0],
  }));
  folderStatus.hidden = Boolean(list.length);
  if (!list.length) {
    folderStatus.textContent = "В этой папке нет файлов результатов.";
    return;
  }
  const previous = localRuns;
  localRuns = list;
  showRuns(localRuns[0].id);
  for (const run of previous) {
    Object.values(run.files).forEach(url => URL.revokeObjectURL(url));
  }
}

async function syncRuns() {
  if (syncing) return;
  syncing = true;
  refresh.disabled = true;
  syncStatus.hidden = true;
  try {
    const options = { cache: "no-cache", signal: AbortSignal.timeout(15000) };
    const branch = await (await request(api + "/branches/main", options)).json();
    const { sha, commit } = branch.commit;
    if (revision !== sha) {
      const tree = await (await request(api + "/git/trees/" + commit.tree.sha + "?recursive=1", options)).json();
      if (tree.truncated) throw new Error("Incomplete run list");
      revision = sha;
      const origin = "https://raw.githubusercontent.com/" + repository + "/" + sha + "/";
      remoteRuns = catalog(tree.tree.filter(entry => entry.type === "blob"), ({ path }) => origin + encodePath(path));
      showRuns();
    } else if (!activeRun) {
      selectRun();
    }
  } catch {
    syncStatus.textContent = "Не удалось обновить список с GitHub.";
    syncStatus.hidden = false;
  } finally {
    syncing = false;
    refresh.disabled = false;
  }
}

const scalingExplorer = new ScalingExplorer(loadScalingRows, scalingRun);

get("worked-round-robin-method").replaceChildren(algorithmButton("Round-Robin", "goods"));

const exampleToggle = get("example-toggle");
let puzzleRemoved = false;
exampleToggle.hidden = false;
exampleToggle.addEventListener("click", () => {
  puzzleRemoved = !puzzleRemoved;
  exampleToggle.setAttribute("aria-pressed", String(puzzleRemoved));
  exampleToggle.textContent = puzzleRemoved ? "Вернуть пазл" : "Убрать пазл";
  get("example-extra").setAttribute("data-removed", String(puzzleRemoved));
  get("example-verdict").textContent = puzzleRemoved
    ? "У Бори осталось 2 балла. Аня предпочитает свою книгу. Эта пара проходит проверку EF1."
    : "4 больше 3. Аня предпочитает набор Бори.";
});

for (const control of [group, size, get("reference"), ...kindControls]) {
  control.addEventListener("change", renderInteractive);
}
get("extended").addEventListener("change", () => {
  for (const name of ["model", "algorithm"]) {
    const details = Array.from(get(name + "-plots").children).find(node => node.className === "radar-details");
    if (details) details.open = true;
  }
  renderInteractive();
});
rate.addEventListener("change", () => {
  showRateDescription(visibleKind);
  for (const [name, entries] of Object.entries(visible)) {
    get(name + "-bars")?.replaceChildren(...bars(entries, visibleKind));
  }
});
promptChoice.addEventListener("change", showPrompt);
runSelect.addEventListener("change", selectRun);
refresh.addEventListener("click", syncRuns);
openFolder.hidden = !("webkitdirectory" in folderInput);
openFolder.addEventListener("click", () => folderInput.click());
folderInput.addEventListener("change", openLocalRuns);

request(catalogueFile)
  .then(response => response.json())
  .then(({ files }) => {
    if (revision) return;
    remoteRuns = catalog(files.map(path => ({ path })));
    showRuns();
  })
  .catch(() => {
    if (!revision) showRuns();
  });
syncRuns();
setInterval(() => {
  if (!document.hidden) syncRuns();
}, 120000);
