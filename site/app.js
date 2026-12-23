"use strict";

const metrics = {
  prop_alpha: { label: "PROP", name: "Пропорциональная доля" },
  ef_alpha: { label: "EF", name: "Отсутствие зависти" },
  ef1_alpha: { label: "EF1", name: "Приближение к EF1" },
  po: { label: "PO", name: "Доля Парето-оптимальных дележей", efficiency: true },
  sw_ratio: { label: "SW", name: "Суммарная эффективность", efficiency: true },
  mms: { label: "MMS", name: "Доля дележей с MMS" },
  efx_alpha: { label: "EFX", name: "Приближение к EFX" },
  sd_ef1: { label: "SD-EF1", name: "Доля дележей с SD-EF1" },
  nw_ratio: { label: "MNW", name: "Доля максимума по Нэшу", efficiency: true },
};
const paperAxes = ["prop_alpha", "ef_alpha", "ef1_alpha", "po", "sw_ratio", "mms"];
const extendedAxes = ["prop_alpha", "ef_alpha", "ef1_alpha", "efx_alpha", "sd_ef1",
  "po", "sw_ratio", "nw_ratio", "mms"];
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const moscowClock = new Intl.DateTimeFormat("ru-RU", {
  timeZone: "Europe/Moscow", year: "numeric", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});
const rateLabel = value => value === null ? "н/д" : percent.format(value);
const archiveFilters = get("archive-filters");
const archiveRows = get("archive-rows");
const archiveSort = [...document.querySelectorAll(".archive-table th[data-sort]")];
const archiveFields = archiveFilters?.elements;
const refresh = get("refresh");
const syncStatus = get("sync-status");
const folderInput = get("local-folder");
const openFolder = get("open-folder");
const folderStatus = get("folder-status");
const kindControls = [...document.querySelectorAll('input[name="kind"]')];
const rate = get("rate");
const rateTitles = {
  ef1: "Доля дележей, прошедших проверку EF1",
  sd_ef1: "Доля дележей, прошедших проверку SD-EF1",
  efx: "Доля дележей, прошедших проверку EFX",
  efx_sd_ef1: "Доля дележей с EFX и SD-EF1",
  all_fair: "Доля дележей с EF1, EFX и SD-EF1",
  mms: "Доля дележей с MMS",
  po: "Доля Парето-оптимальных дележей",
};
const promptChoice = get("prompt-choice");
const rateDescriptions = {
  ef1: {
    goods: "Для каждой пары зависти либо нет, либо её можно устранить, мысленно убрав одну вещь из чужого набора.",
    chores: "Для каждой пары зависти либо нет, либо её можно устранить, мысленно убрав одну работу из своего набора.",
  },
  sd_ef1: "Условие EF1 должно выполняться для любых численных оценок с тем же порядком предпочтений.",
  efx: {
    goods: "Зависть должна исчезнуть, какую бы вещь с оценкой выше нуля ни убрали из чужого набора.",
    chores: "Зависть должна исчезнуть, какую бы работу с ненулевой стоимостью ни убрали из своего набора.",
  },
  efx_sd_ef1: "Один и тот же делёж проходит проверки EFX и SD-EF1.",
  all_fair: "Один и тот же делёж проходит проверки EF1, EFX и SD-EF1.",
  mms: "Каждый участник получает не меньше своей гарантированной ценности благ или не больше гарантированного предела затрат.",
  po: "Делёж Парето-оптимален, если нельзя улучшить результат одного участника без ухудшения результата другого.",
};
const settings = new WeakMap();
const observer = new ResizeObserver(entries => {
  for (const { target } of entries) drawRadar(target);
});

function createFacet(id, onChange) {
  const control = get(id);
  const summary = control.querySelector("summary");
  const options = control.querySelector(".facet-options");
  const allLabel = summary.textContent;
  const label = control.parentElement.firstChild.textContent.trim();
  let entries = new Map();
  let selected = null;
  let selectAll;

  function matches(value) {
    return selected === null || selected.has(value);
  }

  function sync() {
    const count = selected === null ? entries.size : selected.size;
    const text = selected === null ? allLabel : count === 1 ? entries.get([...selected][0]) : `Выбрано ${count}`;
    const titles = selected ? [...selected].map(key => entries.get(key)).join(", ") : "";
    summary.textContent = count > 1 && selected ? titles : text;
    summary.title = titles || text;
    control.classList.toggle("restricted", selected !== null);
    summary.setAttribute("aria-label", `${label} · ${summary.title}`);
    selectAll.checked = count === entries.size;
    selectAll.indeterminate = count > 0 && count < entries.size;
    for (const input of options.querySelectorAll("input[data-option]")) input.checked = matches(input.value);
  }

  function checkbox(text, value) {
    const item = element("label");
    const input = element("input");
    input.type = "checkbox";
    if (value !== undefined) {
      input.dataset.option = "";
      input.value = value;
    }
    item.append(input, document.createTextNode(text));
    options.append(item);
    return input;
  }

  options.addEventListener("change", event => {
    selected = event.target === selectAll
      ? selectAll.checked ? null : new Set()
      : new Set([...options.querySelectorAll("input[data-option]:checked")].map(input => input.value));
    if (selected?.size === entries.size) selected = null;
    sync();
    onChange();
  });
  control.addEventListener("keydown", event => {
    if (event.key === "Escape" && control.open) {
      control.open = false;
      summary.focus();
    }
  });
  summary.addEventListener("click", () => {
    for (const other of document.querySelectorAll(".facet[open]")) if (other !== control) other.open = false;
  });

  return {
    matches,
    restricted: () => selected !== null,
    values: () => selected && [...selected],
    restore(values) {
      if (!Array.isArray(values)) return;
      selected = new Set(values.filter(value => entries.has(value)));
      if (values.length && !selected.size) selected = null;
      sync();
    },
    reset() {
      selected = null;
      if (selectAll) sync();
    },
    fill(choices) {
      const next = new Map(choices);
      if (selectAll && entries.size === next.size && [...next].every(([key, text]) => entries.get(key) === text)) return;
      if (selected !== null) {
        const remaining = new Set([...selected].filter(value => next.has(value)));
        selected = remaining.size ? remaining : null;
      }
      entries = next;
      options.replaceChildren();
      selectAll = checkbox("Выбрать всё");
      for (const [value, text] of entries) checkbox(text, value);
      sync();
    },
  };
}

document.addEventListener("click", event => {
  for (const control of document.querySelectorAll(".facet[open]")) {
    if (!control.contains(event.target)) control.open = false;
  }
});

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

function coverage(entry, key) {
  return number.format(entry.defined[key] ?? 0) + " из " + number.format(entry.count);
}

function scoreCell(entry, key) {
  const value = entry.values[key];
  const cell = element("td", ["total", "gap"].includes(key) && value != null ? number.format(value) : rateLabel(value));
  cell.append(element("small", coverage(entry, key), "coverage"));
  return cell;
}

function radar(entry, axes, kind) {
  const card = element("article", undefined, entry.is_model ? "radar-card model" : "radar-card");
  const canvas = element("canvas");
  const tip = element("div", undefined, "chart-tip");
  tip.hidden = true;
  canvas.setAttribute("role", "img");
  const labels = axes.map(key => metrics[key].label + " " + rateLabel(entry.values[key]) + " (" + coverage(entry, key) + ")");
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
  const counts = [...groupBy(axes, key => coverage(entry, key))].map(([count, keys]) =>
    keys.map(key => metrics[key].label).join(", ") + " — " + count);
  card.append(title, canvas, tip, element("p", counts.join(". "), "radar-counts"));
  return card;
}

function bars(entries, kind) {
  return entries.map(entry => {
    const value = entry.values[rate.value];
    const row = element("div");
    const header = element("div", undefined, "bar-head");
    const result = element("strong", rateLabel(value));
    const passed = entry.passed[rate.value];
    const detail = passed == null ? "" : "Прошли " + number.format(passed) + ". ";
    result.append(element("small", detail + "Учтено " + coverage(entry, rate.value), "coverage"));
    header.append(methodTitle(entry, kind), result);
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
    row.append(method, ...["valid", "ef1", "efx", "sd_ef1", "all_fair", "po", "mms", "total", "gap"].map(key => scoreCell(entry, key)));
    return row;
  });
}

function downloadLink(path, label, filename) {
  const link = element("a", label);
  link.href = path;
  if (path.startsWith("https://") || (filename === "report.html" && !path.startsWith("blob:"))) {
    link.target = "_blank";
    link.rel = "noopener";
  } else {
    link.download = filename;
  }
  return link;
}

const repository = "EvgeniiZhidkov/delezhii_project";
const api = "https://api.github.com/repos/" + repository;
const combinedChores = "runs/e1_10sizes-3x6-to-10x50_150matrices_deepseek-flash_combined_20261209";
const pilotRun = "runs/3x6_5matrices_gpt-6.1-sol_4prompts";
const scalingRun = "runs/10sizes-3x6-to-10x50_1000matrices_algorithms";
const fileTypes = /^((?:public_)?results\.csv|manifest\.json|model_details\.json|summary\.csv|review_status\.csv|radar_summary\.csv|bootstrap\.csv|(?:paper|extended)_radar_[12]\.pdf|scaling_summary\.csv|scaling_(?:paper|n|m)_(?:goods|chores)\.png|no_efx_chores\.csv|(?:answers|allocations|explanations)\.jsonl|report\.html)$/;
const groupLabels = {
  paper: "Похожие предпочтения (paper)",
  uniform: "Независимые оценки (uniform)",
  "r=2": "Оценки 1 и 2",
  "r=5": "Оценки 1 и 5",
  "r=10": "Оценки 1 и 10",
  no_ef: "No EF (no_ef)",
  no_efx: "No EFX (no_efx)",
};
const fields = ["valid", "gap", ...Object.keys(metrics), "ef1", "efx", "efx_sd_ef1", "all_fair", "mnw", "total"];
const compareNames = new Intl.Collator("ru", { numeric: true }).compare;
const catalogueFile = document.currentScript.dataset.results || "data.json";
const runNamePattern = /^e1_([^_]+)_(\d+)matri(?:x|ces)_(.+)_(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})_([a-f\d]+)$/;
const reportFiles = [
  ["scaling_summary.csv", "Масштабирование · CSV"],
  ["no_efx_chores.csv", "Контрпримеры для EFX · CSV"],
];
const encodePath = path => path.split("/").map(encodeURIComponent).join("/");
const scoresFile = files => files["results.csv"] ? "results.csv" : "public_results.csv";

const plural = new Intl.PluralRules("ru");

function quantity(count, one, few, many) {
  const category = plural.select(count);
  return number.format(count) + " " + (category === "one" ? one : category === "few" ? few : many);
}

async function runProfile(id, files) {
  const csv = files[scoresFile(files)] || files["scaling_summary.csv"];
  if (!csv) return { kinds: ["chores"] };
  if (!csv.file) return (await catalogueData).profiles?.[id] || {};
  const rows = parseCsv(await csv.file.text());
  return {
    kinds: [...new Set(rows.map(row => row.kind))],
    heuristic: rows.some(row => row.source === "heuristic"),
  };
}

function archiveMetadata(id, files, { kinds = [], heuristic }) {
  const folder = id.split("/").at(-1);
  const match = runNamePattern.exec(folder);
  const shape = match?.[1] || /(?:[/_])((?:\d+sizes-)?\d+x\d+(?:-to-\d+x\d+)?)(?:_|$)/.exec(id)?.[1];
  const range = /^(\d+)sizes-(.+)-to-(.+)$/.exec(shape);
  const size = (range ? range.slice(2).join("–") : shape || "").replaceAll("x", "×");
  const count = match?.[2] || /_(\d+)matri(?:x|ces)(?:_|$)/.exec(folder)?.[1];
  const tags = (match?.[3] || folder).split("_");
  const summary = folder === "scaling_no_ef";
  const algorithm = tags.includes("algorithms") || summary;
  const archive = id.startsWith("runs/legacy_");
  const modelId = tags.find(tag => /^(?:gpt|claude|gemini|deepseek|o\d)-/i.test(tag));
  const multiModel = tags.find(tag => /^\d+models$/.test(tag));
  const model = ({ "deepseek-flash": "DeepSeek Flash", "gpt-6.1-sol": "GPT-6.1 Sol" })[modelId]
    || modelId || (multiModel ? quantity(parseInt(multiModel, 10), "модель", "модели", "моделей")
      : algorithm ? "Без модели" : files["model_details.json"] ? "Не указана" : "");
  const goods = kinds.includes("goods");
  const chores = kinds.includes("chores");
  const domain = goods && chores ? "Оба" : goods ? "Блага" : chores ? "Обязанности" : "—";
  let scenario = "Model";
  if (summary || tags.includes("no-ef")) scenario = "No EF";
  else if (tags.includes("no-efx")) scenario = "No EFX";
  else if (tags.includes("free-check-short")) scenario = "Самопроверка · номера получателей";
  else if (tags.includes("free-check-compact")) scenario = "Самопроверка · короткая таблица";
  else if (id === combinedChores || tags.includes("free-check")) scenario = "Free + Self-check";
  else if (tags.includes("free")) scenario = "Free";
  else if (tags.includes("ef1-welfare")) scenario = "EF1 + Welfare";
  else if (tags.includes("4prompts")) scenario = "Free / EF1 / PROP / Welfare";
  else if (algorithm && heuristic) scenario = "Heuristic vs Exact";
  else if (algorithm) scenario = range ? "Scaling" : "Baseline";
  else if (archive) scenario = heuristic ? "Model vs Heuristic" : "Model vs Baseline";
  const time = match ? `${match[4]}-${match[5]}-${match[6]}T${match[7]}:${match[8]}:${match[9]}Z` : "";
  const legacyCounts = {
    "runs/legacy_3x6_reports/algorithms_3x6_n20": 100,
    "runs/legacy_3x6_reports/model_gpt-6.1-sol": 25,
    "runs/e1_10sizes-3x6-to-10x50_1000matrices_algorithms_20261124T192208_aaf8ee2b/scaling_no_ef": 200,
  };
  const matrices = count ? Number(count) : legacyCounts[id] ?? null;
  const source = archive ? "Архив" : id === pilotRun ? "Пилот" : !files[scoresFile(files)] ? "Сводка" : "";
  const label = [scenario, algorithm ? "" : model, source,
    matrices && quantity(matrices, "матрица", "матрицы", "матриц"), size].filter(Boolean).join(" · ");
  return { scenario, source, label, model, domain, size, matrices, time };
}

function datedRunLabel(run) {
  const time = run.localTime;
  return run.label + (time ? " · " + time.date + " " + time.clock + " МСК" : "");
}

function localArchiveTime(time) {
  const timestamp = Date.parse(time);
  if (!Number.isFinite(timestamp)) return null;
  const parts = Object.fromEntries(moscowClock.formatToParts(timestamp).map(({ type, value }) => [type, value]));
  return {
    timestamp,
    day: `${parts.year}-${parts.month}-${parts.day}`,
    date: `${parts.day}.${parts.month}.${parts.year}`,
    clock: `${parts.hour}:${parts.minute}:${parts.second}`,
  };
}

async function catalog(blobs, fileURL = ({ path }) => encodePath(path)) {
  const folders = new Map();
  for (const blob of blobs) {
    const { path, sha } = blob;
    const match = /^runs\/(.+)\/([^/]+)$/.exec(path);
    if (!match) continue;
    const [, , filename] = match;
    if (!fileTypes.test(filename)) continue;
    const id = path.slice(0, -filename.length - 1);
    if (!folders.has(id)) folders.set(id, { id, files: {}, versions: [] });
    const folder = folders.get(id);
    folder.files[filename] = blob;
    folder.versions.push(sha ? path + ":" + sha : path);
  }
  const runs = await Promise.all([...folders.values()].filter(({ files }) =>
    files[scoresFile(files)] || files["scaling_summary.csv"] || files["no_efx_chores.csv"])
    .map(async ({ files, versions, ...folder }) => ({
      ...folder,
      ...archiveMetadata(folder.id, files, await runProfile(folder.id, files)),
      files: Object.fromEntries(Object.entries(files).map(([name, blob]) => [name, fileURL(blob)])),
      version: versions.sort().join("\n"),
    })));
  runs.sort((a, b) => Number(Boolean(b.files[scoresFile(b.files)])) - Number(Boolean(a.files[scoresFile(a.files)]))
      || compareNames(a.label, b.label));
  await Promise.all(runs.map(async run => {
    if (!run.time) {
      const manifest = await optionalJson(run.files["manifest.json"], { signal: AbortSignal.timeout(3000) });
      run.time = manifest?.started_at_utc || "";
    }
    run.localTime = localArchiveTime(run.time);
  }));

  return runs;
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

function optionalJson(url, options) {
  return url ? request(url, options).then(response => response.json()).catch(() => null) : null;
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
const instanceKey = row => JSON.stringify([row.setting, row.group, row.base_id]);

function jointRate(row, keys) {
  const checks = keys.map(key => numeric(row[key]));
  return checks.includes(null) ? null : Number(checks.every(value => value === 1));
}

function scoredRows(rows) {
  return rows.filter(row => row.setting && row.method && Object.hasOwn(kinds, row.kind)).map(row => ({
    ...row,
    efx_sd_ef1: jointRate(row, ["efx", "sd_ef1"]),
    all_fair: jointRate(row, ["ef1", "efx", "sd_ef1"]),
  }));
}

function scalingCounts(rows) {
  return new Map([...groupBy(rows, row => row.setting)].map(([setting, scores]) => [
    setting, Math.max(...scores.map(row => numeric(row.n_expected) ?? 0)),
  ]));
}

if (page === "run") {
  new ResizeObserver(([entry]) => {
    const box = entry.target;
    get("matrix-hint").hidden = box.scrollWidth <= box.clientWidth;
  }).observe(get("matrix-counts").parentElement);
}

function showMatrixCounts(rows, scaling, noEfx) {
  const table = get("matrix-counts");
  table.replaceChildren();
  const inputs = rows?.length ? rows : scaling?.length ? scaling
    : noEfx.map(row => ({ ...row, kind: "chores", group: "no_efx", base_id: 0 }));
  const summaryOnly = inputs === scaling;
  const groups = [...new Set(inputs.map(row => row.group).filter(Boolean))].sort(compareNames);
  const header = table.createTHead().insertRow();
  for (const title of ["Сценарий", "n × m", "Всего", ...groups]) {
    const th = element("th", title);
    th.scope = "col";
    th.title = groupLabels[title] || title;
    header.append(th);
  }
  const body = table.createTBody();
  const footer = table.createTFoot();
  function addCounts(section, kind, size, subset) {
    const row = section.insertRow();
    const label = element("th", kinds[kind]);
    label.scope = "row";
    row.append(label, element("td", size));
    const unique = scores => new Set(scores.map(instanceKey)).size;
    const count = summaryOnly
      ? [...scalingCounts(subset).values()].reduce((a, b) => a + b, 0)
      : unique(subset);
    row.append(element("td", number.format(count)));
    for (const group of groups) {
      row.append(element("td", number.format(unique(subset.filter(r => r.group === group)))));
    }
  }
  for (const kind of Object.keys(kinds)) {
    const domain = inputs.filter(row => row.kind === kind);
    if (!domain.length) continue;
    const sizes = groupBy(domain, row => row.setting);
    for (const size of [...sizes.keys()].sort(compareNames)) addCounts(body, kind, size, sizes.get(size));
    if (sizes.size > 1) addCounts(footer, kind, "Все размеры", domain);
  }
  get("matrix-note").textContent = summaryOnly
    ? "В сводке указано только число матриц каждого размера."
    : "Здесь показан весь прогон. Для благ и обязанностей каждую матрицу учитываем один раз независимо от числа методов и повторов.";
  const legend = get("matrix-groups");
  legend.replaceChildren();
  for (const group of groups) {
    const label = groupLabels[group];
    if (!label || group.startsWith("r=")) continue;
    const entry = element("span");
    entry.append(element("code", group), " — " + label.split(" (")[0].toLowerCase());
    legend.append(entry);
  }
  legend.hidden = !legend.childElementCount;
  get("matrix-details").hidden = false;
}

function showOverview(rows, scaling, noEfx) {
  showMatrixCounts(rows, scaling, noEfx);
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
  get("run-size-label").textContent = counts.size === 1 ? "Участники × предметы" : "Размеров задач";
  get("run-size").textContent = counts.size === 1
    ? counts.keys().next().value.replace("×", " × ") : number.format(counts.size);
  get("run-matrices").textContent = number.format(total);
  get("run-answers").textContent = number.format(modelRows.length);
  get("run-variants").textContent = number.format(promptCount);
  get("run-model").hidden = !modelRows.length;
  get("run-prompts").hidden = !promptCount;
  get("run-stats").hidden = false;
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
  return [modelName(method, data) || "Модель не указана", ...variants].join(" · ");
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

function instanceScores(rows, validOnly) {
  return new Map([...groupBy(rows, instanceKey)].map(([id, repeats]) => [id, {
    ...averages(validOnly ? repeats.filter(row => numeric(row.valid) === 1) : repeats),
    valid: average(repeats, "valid"),
  }]));
}

function summarize(rows, data = activeData, validOnly = false, count = new Set(rows.map(instanceKey)).size) {
  return [...groupBy(rows, row => row.method)].map(([method, scores]) => {
    const instances = [...instanceScores(scores, validOnly).values()];
    const values = averages(instances);
    const isModel = scores[0].source === "model";
    const label = isModel ? modelLabel(method, data) : method;
    // Coverage counts distinct matrices, before averaging groups within a base.
    const defined = {}, passed = {};
    for (const key of fields) {
      const observed = instances.map(row => row[key]).filter(value => value != null);
      defined[key] = observed.length;
      if (observed.length && observed.every(value => value === 0 || value === 1)) {
        passed[key] = observed.filter(value => value === 1).length;
      }
    }
    return { method, label, is_model: isModel, values, count, defined, passed };
  });
}

function fillSelect(control, options, preferred = control.value) {
  control.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  if (options.some(([value]) => value === preferred)) control.value = preferred;
}

let remoteRuns = [];
let localRuns = [];
let localLoad = 0;
let linkedRun = new URLSearchParams(location.search).get("run");
// Only the same-origin tab that opened a local report can supply its files.
window.getLocalRuns = () => localRuns;
if ([linkedRun, new URLSearchParams(location.search).get("other")].some(id => id?.startsWith("local:")) && window.opener) {
  try {
    const source = window.opener.getLocalRuns?.() || [];
    // Each tab owns its object URLs so the archive can open another folder.
    localRuns = source.map(run => ({
      ...run,
      files: Object.fromEntries(Object.entries(run.localFiles).map(([name, file]) =>
        [name, URL.createObjectURL(file)])),
    }));
  } catch {
    // The source tab navigated away. Offer to reopen the folder.
  }
}
let archiveLoaded = false;
let archiveSortKey = "time";
let archiveSortDirection = "descending";
let activeRun;
let activeData;
let visible = {};
let visibleKind;
let promptExamples = new Map();
let loadId = 0;
let revision;
let syncing = false;

const archiveFacets = archiveFilters && Object.fromEntries(["scenario", "model", "domain", "size"]
  .map(key => [key, createFacet("archive-" + key, showArchive)]));
const resultFacets = rate && Object.fromEntries(["size", "group", "methods"]
  .map(key => [key, createFacet(key, renderInteractive)]));
const resetFacets = facets => Object.values(facets).forEach(facet => facet.reset());
const hasFacetSelection = facets => Object.values(facets).some(facet => facet.restricted());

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
  const groups = [...new Set(domain.map(row => row.group))];
  const methods = new Map(domain.map(row => [row.method, row.source === "model" ? modelLabel(row.method) : row.method]));
  resultFacets.size.fill(sizes.map(value => [value, value]));
  resultFacets.group.fill(groups.map(key => [key, groupLabels[key] || key]));
  resultFacets.methods.fill(methods);
  get("size-field").hidden = sizes.length === 1;
  get("group-field").hidden = groups.length === 1;
  get("method-field").hidden = methods.size === 1;
  get("reset-results").disabled = !hasFacetSelection(resultFacets);
  const pool = domain.filter(row => resultFacets.size.matches(row.setting) && resultFacets.group.matches(row.group));
  return { kind: kind.value, rows: pool.filter(row => resultFacets.methods.matches(row.method)), pool };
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
    element("summary", "Радарные диаграммы"), legend,
    element("p", "На радаре и в таблице PO и MMS показывают долю дележей, прошедших соответствующую проверку. Для EF1 на радаре показана степень приближения, а в таблице — доля успешных проверок.", "chart-note"),
    radars,
  );
  const details = element("div", undefined, "detail-grid");
  const barPanel = element("section", undefined, "panel");
  const barRows = element("div", undefined, "bars");
  barRows.id = name + "-bars";
  barRows.append(...bars(entries, kind));
  const barTitle = element("h3", rateTitles[rate.value]);
  barTitle.id = name + "-bar-title";
  barPanel.append(barTitle, barRows);
  const scorePanel = element("section", undefined, "panel");
  const scroll = element("div", undefined, "table-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", "Таблица результатов");
  const scores = element("table", undefined, "metric-table");
  const header = scores.createTHead().insertRow();
  for (const label of [name === "model" ? "Модель и инструкция" : "Метод",
    "Формат", "EF1", "EFX", "SD-EF1", "Все три", "PO", "MMS", kind === "goods" ? "Полезность" : "Затраты", "Разрыв с EF1-opt"]) {
    const cell = element("th", label);
    cell.scope = "col";
    if (label === "Все три") cell.title = "EF1, EFX и SD-EF1";
    header.append(cell);
  }
  scores.createTBody().append(...table(entries, kind));
  for (const row of scores.tBodies[0].rows) {
    for (const cell of [...row.cells].slice(1)) cell.dataset.label = header.cells[cell.cellIndex].textContent;
  }
  scroll.append(scores);
  scorePanel.append(element("h3", "Таблица результатов"), scroll,
    element("p", "Под каждым значением указано, для скольких матриц из выбранных рассчитана метрика.", "chart-note"));
  details.append(barPanel, scorePanel);
  plots.replaceChildren(details, radarDetails);
  radars.querySelectorAll("canvas").forEach(canvas => observer.observe(canvas));
}

function showPrompt() {
  const prompt = promptExamples.get(promptChoice.value);
  get("prompt-caption").textContent = prompt
    ? [prompt.setting, groupLabels[prompt.group] || prompt.group, "Матрица " + prompt.base_id].join(" · ")
    : "";
  get("prompt-text").textContent = prompt?.text || "";
}

function renderPrompts(kind, entries) {
  const methods = new Set(entries.map(entry => entry.method));
  promptExamples = new Map();
  for (const example of activeData.prompts) {
    if (example.kind !== kind || !resultFacets.size.matches(example.setting) || !methods.has(example.method)) continue;
    if (!resultFacets.group.matches(example.group)) continue;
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
  const { rows, kind, pool } = updateFilters();
  visibleKind = kind;
  const count = new Set(pool.map(instanceKey)).size;
  const answers = rows.filter(row => row.source === "model").length;
  const sizes = [...new Set(rows.map(row => row.setting))].sort(compareNames);
  get("selection").textContent = rows.length
    ? kinds[kind] + " · " + quantity(count, "матрица", "матрицы", "матриц") + " · "
      + (sizes.length === 1 ? sizes[0] : quantity(sizes.length, "размер", "размера", "размеров"))
      + (answers ? " · " + quantity(answers, "ответ модели", "ответа модели", "ответов модели") : "")
    : "По выбранным фильтрам дележей нет. Измените выбор или сбросьте фильтры.";
  showRateDescription(kind);
  const axes = get("extended").checked ? extendedAxes : paperAxes;
  const entries = summarize(rows, activeData, get("valid-only").checked, count);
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
  const fullView = !hasFacetSelection(resultFacets) && new Set(activeData.rows.map(row => row.setting)).size === 1;
  showDownloads(files, [
    ...(fullView ? [[pdf, "График · PDF"]] : []),
    [scoresFile(files), "Результаты · CSV"],
    ["summary.csv", "Группы · CSV"],
    ["radar_summary.csv", "Оси радара · CSV"],
    ["bootstrap.csv", "Интервалы · CSV"],
    ["report.html", "Сводка с повторами · HTML"],
    ["answers.jsonl", "Исходные ответы · JSONL"],
    ["allocations.jsonl", "Распределения · JSONL"],
    ["explanations.jsonl", "Разборы · JSONL"],
    ["review_status.csv", "Нарушения EF1 и наличие объяснений · CSV"],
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
  container.replaceChildren(element("p", "1 000 матриц для 10 размеров. Слева сравниваем разное число участников при 15 предметах. Справа меняем число предметов при 5 участниках.", "chart-note"));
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
  for (const label of ["Размер", "Тип задачи", "Метод", "Метрика", "Среднее", "С оценкой / всего"]) {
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
      rateLabel(numeric(row.mean)), number.format(numeric(row.n_defined) ?? 0) + " / " + number.format(numeric(row.n_expected) ?? 0)];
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
    report.append(element("h2", "Результаты по размерам задачи"));
    const stats = (count ? quantity(count, "матрица", "матрицы", "матриц") + " · " : "")
      + quantity(sizes.size, "размер", "размера", "размеров");
    report.append(element("p", stats, "chart-note"));
    const runId = activeRun.id;
    if ([...groupBy(scaling, row => row.kind).values()].some(rows =>
      scalingSlices(rows, "n_agents", "n_items").size || scalingSlices(rows, "n_items", "n_agents").size)) {
      const link = element("a", "Открыть интерактивные графики", "chart-note");
      setRunLink(link, runId, "scaling.html");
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
    report.append(element("h2", "Когда EFX недостижимо для обязанностей"));
    const count = new Set(noEfx.map(row => row.setting)).size;
    report.append(element("p", quantity(count, "матрица", "матрицы", "матриц"), "chart-note"));
    const scroll = element("div", undefined, "table-scroll");
    scroll.tabIndex = 0;
    scroll.setAttribute("aria-label", "Результаты на контрпримерах для EFX");
    const data = element("table");
    const head = data.createTHead().insertRow();
    for (const label of ["Размер", "Метод", "EF1", "SD-EF1", "EFX", "Приближение к EFX", "SW"]) {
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

async function selectRun(run) {
  if (run && activeRun?.id === run.id && activeRun.version === run.version) return;
  const id = ++loadId;
  activeRun = run;
  activeData = null;
  resetFacets(resultFacets);
  get("filters").hidden = true;
  get("interactive").hidden = true;
  get("report").hidden = true;
  get("run-stats").hidden = true;
  get("matrix-details").hidden = true;
  get("review-coverage").hidden = true;
  get("run-results").hidden = !run;
  get("retry-run").hidden = true;
  get("downloads").replaceChildren();
  observer.disconnect();
  get("compare-run").hidden = !run;
  if (!run) return;
  setRunLink(get("compare-run"), run.id, "compare.html");
  document.title = run.label + " — E1";
  get("active-run-title").textContent = datedRunLabel(run);
  get("selection").textContent = "Загрузка результатов…";

  const { files } = run;
  const csv = key => files[key] ? fetchCsv(files[key]) : null;
  try {
    const [rows, manifest, modelDetails, scaling, noEfx, reviews] = await Promise.all([
      csv(scoresFile(files)),
      optionalJson(files["manifest.json"]),
      optionalJson(files["model_details.json"]),
      csv("scaling_summary.csv"),
      csv("no_efx_chores.csv"),
      csv("review_status.csv"),
    ]);
    if (id !== loadId) return;
    const scores = rows && scoredRows(rows);
    if (!scores?.length && !scaling?.length && !noEfx?.length) throw new Error("Empty run");
    activeData = {
      rows: scores?.length ? scores : null,
      ...modelMetadata(manifest, modelDetails),
    };
    get("selection").textContent = "";
    get("filters").hidden = !activeData.rows;
    get("interactive").hidden = !activeData.rows;
    showOverview(scores, scaling, noEfx);
    if (reviews?.length) {
      const covered = reviews.filter(row => numeric(row.reviewed) === 1).length;
      const note = get("review-coverage");
      note.hidden = false;
      note.textContent = "Итоговых распределений модели с нарушением EF1 во всём прогоне — " +
        reviews.length + ". Для " + covered + " из них есть объяснение модели.";
    }
    renderInteractive();
    renderReports({ scaling, noEfx }, files, Boolean(activeData.rows));
  } catch {
    if (id !== loadId) return;
    activeRun = undefined;
    get("selection").textContent = "Не удалось загрузить результаты прогона.";
    get("retry-run").hidden = false;
  }
}

function setRunLink(link, id, file) {
  const url = new URL(file, location.href);
  url.searchParams.set("run", id);
  link.href = url;
  // A local file URL belongs to the tab that opened the folder.
  if (id.startsWith("local:")) {
    link.target = "_blank";
    link.rel = "opener";
  }
}

function archiveRow(run) {
  const row = element("tr");
  row.dataset.run = run.id;
  const scenario = element("th");
  scenario.scope = "row";
  const link = element("a", run.scenario, "run-link");
  setRunLink(link, run.id, "run.html");
  link.setAttribute("aria-label", datedRunLabel(run));
  const nameCell = element("div", undefined, "run-name");
  nameCell.append(pairCheckbox(run), link);
  scenario.append(nameCell);
  if (run.source) scenario.append(element("span", run.source, "run-source"));
  if (run.id.startsWith("local:")) scenario.append(element("span", "С компьютера", "run-source"));

  const time = element("td", run.localTime ? undefined : "—");
  if (run.localTime) {
    const date = element("time", run.localTime.date + " ");
    date.dateTime = run.time;
    date.append(element("span", run.localTime.clock, "run-clock"));
    time.append(date);
  }

  const files = element("td");
  const name = [scoresFile(run.files), "scaling_summary.csv", "no_efx_chores.csv"]
    .find(filename => run.files[filename]);
  const csv = downloadLink(run.files[name], "CSV", name);
  csv.setAttribute("aria-label", "CSV · " + datedRunLabel(run));
  files.append(csv);
  if (run.files["report.html"]) {
    const report = downloadLink(run.files["report.html"], "Сводка", "report.html");
    report.setAttribute("aria-label", "Сводный отчёт · " + run.label);
    files.append(report);
  }
  const plot = "scaling_paper_goods.png";
  if (run.files[plot]) {
    const image = downloadLink(run.files[plot], "PNG", plot);
    image.setAttribute("aria-label", "PNG · Размер задачи для благ");
    files.append(image);
  }
  const count = run.matrices === null ? "—" : number.format(run.matrices);
  row.append(scenario, element("td", run.model === "Без модели" ? "Алгоритмы" : run.model || "—"), element("td", run.domain === "Оба" ? "Блага и обязанности" : run.domain), element("td", run.size || "—"),
    element("td", count, "archive-number"), time, files);
  row.cells[4].append(element("span", matricesSuffix(run.matrices), "matrix-unit"));
  return row;
}

function matricesSuffix(count) {
  return count == null ? "" : " " + quantity(count, "матрица", "матрицы", "матриц").split(" ").at(-1);
}

const archiveKey = "e1.archive.v1";
let archiveRestored = false;
function rememberArchive() {
  if (!archiveRestored || localRuns.length) return;
  const { search, from, to } = archiveFields;
  const facets = Object.fromEntries(Object.entries(archiveFacets).map(([key, facet]) => [key, facet.values()]));
  try {
    sessionStorage.setItem(archiveKey, JSON.stringify({
      search: search.value, from: from.value, to: to.value, facets,
      archiveSortKey, archiveSortDirection, picked: [...pickedRuns],
    }));
  } catch { /* Storage may be disabled. */ }
}

function restoreArchive() {
  archiveRestored = true;
  try {
    const saved = JSON.parse(sessionStorage.getItem(archiveKey));
    if (!saved) return;
    for (const key of ["search", "from", "to"]) archiveFields[key].value = saved[key] || "";
    for (const [key, facet] of Object.entries(archiveFacets)) facet.restore(saved.facets?.[key]);
    if (archiveSort.some(header => header.dataset.sort === saved.archiveSortKey)) {
      archiveSortKey = saved.archiveSortKey;
      archiveSortDirection = saved.archiveSortDirection;
    }
    for (const id of saved.picked.slice(0, 2)) pickedRuns.add(id);
  } catch { /* Use defaults if a saved selection is unreadable. */ }
}

function compareArchiveRuns(a, b) {
  const byTime = archiveSortKey === "time";
  const first = byTime ? a.localTime?.timestamp ?? null : a[archiveSortKey];
  const second = byTime ? b.localTime?.timestamp ?? null : b[archiveSortKey];
  const missing = Number(first === null || first === "") - Number(second === null || second === "");
  const order = byTime || archiveSortKey === "matrices" ? first - second : compareNames(first, second);
  return missing || order * (archiveSortDirection === "ascending" ? 1 : -1)
    || compareNames(b.time, a.time) || compareNames(a.id, b.id);
}

function showArchive() {
  const runs = [...localRuns, ...remoteRuns];
  const { search, from, to } = archiveFields;
  const normalize = value => value.toLocaleLowerCase("ru").replace(/[xх×]/g, "×").trim();
  const words = normalize(search.value).split(/[\s,;]+/).filter(Boolean);
  const matching = runs.filter(run => {
    const day = run.localTime?.day || "";
    const fields = [run.id, run.label, run.model === "Без модели" ? "Алгоритмы" : "", run.domain === "Оба" ? "Оба Блага Обязанности" : run.domain, run.model, run.size, run.matrices, day];
    if (day) fields.push(run.localTime.date, run.localTime.clock);
    const haystack = normalize(fields.join(" "));
    return words.every(word => haystack.includes(word))
      && Object.entries(archiveFacets).every(([key, facet]) => facet.matches(run[key]))
      && (!from.value || (day && day >= from.value))
      && (!to.value || (day && day <= to.value));
  }).sort(compareArchiveRuns);

  for (const header of archiveSort) {
    if (header.dataset.sort === archiveSortKey) header.setAttribute("aria-sort", archiveSortDirection);
    else header.removeAttribute("aria-sort");
  }
  get("reset-archive").disabled = !hasFacetSelection(archiveFacets) && ![search, from, to].some(field => field.value);
  get("run-count").textContent = runs.length
    ? `Показано ${number.format(matching.length)} из ${number.format(runs.length)}`
    : archiveLoaded ? "" : "Загрузка списка прогонов…";
  const empty = get("archive-empty");
  empty.hidden = !archiveLoaded || Boolean(matching.length);
  empty.textContent = !runs.length ? "Прогонов пока нет. Обновите список или откройте папку с результатами."
    : from.value && to.value && from.value > to.value ? "Укажите конечную дату не раньше начальной."
    : "Нет подходящих прогонов. Измените или сбросьте фильтры.";
  get("archive-scroll").hidden = !matching.length;
  const filtersUsed = Object.values(archiveFacets).filter(facet => facet.restricted()).length + Number(Boolean(from.value || to.value));
  get("toggle-filters").textContent = filtersUsed ? "Фильтры (" + filtersUsed + ")" : "Фильтры";
  get("mobile-sort").hidden = !matching.length;
  get("sort-column").value = archiveSortKey;
  get("sort-direction").textContent = archiveSortDirection === "ascending" ? "По возрастанию" : "По убыванию";
  if (from.value && to.value && from.value > to.value) archiveFilters.querySelector(".archive-period").open = true;
  const dates = [from.value, to.value].map(day => day && day.split("-").reverse().join("."));
  archiveFilters.querySelector(".archive-period summary").textContent = dates.some(Boolean)
    ? [dates[0] && "С " + dates[0], dates[1] && "по " + dates[1], "(МСК)"].filter(Boolean).join(" ")
    : "Период (МСК)";
  archiveRows.replaceChildren(...matching.map(archiveRow));
  updatePairSelection(runs);
}

function showRuns() {
  const runs = [...localRuns, ...remoteRuns];
  archiveLoaded = true;
  if (page === "index") {
    archiveFilters.hidden = !runs.length;
    for (const [key, facet] of Object.entries(archiveFacets)) {
      const values = [...new Set(runs.map(run => run[key]).filter(Boolean))].sort(compareNames);
      const labels = { "Оба": "Блага и обязанности", "Блага": "Только блага", "Обязанности": "Только обязанности" };
      facet.fill(values.map(value => [value, key === "domain" ? labels[value] || value : value]));
    }
    if (runs.length && !archiveRestored) {
      restoreArchive();
    }
    showArchive();
    return;
  }
  if (page === "compare") {
    showComparisonOptions(runs);
    return;
  }
  const requested = runs.find(run => run.id === linkedRun);
  if (page === "scaling") {
    const missing = linkedRun && !requested?.files["scaling_summary.csv"];
    get("link-status").hidden = !missing;
    scalingExplorer.setRuns(runs, linkedRun);
    showScalingOverview();
    return;
  }
  get("run-loading").hidden = true;
  get("link-status").hidden = Boolean(requested);
  get("reopen").hidden = Boolean(requested);
  selectRun(requested);
}

async function openLocalRuns() {
  const id = ++localLoad;
  const blobs = [...folderInput.files].filter(file => fileTypes.test(file.name)).map(file => {
    const relative = file.webkitRelativePath;
    return { path: relative.startsWith("runs/") ? relative : "runs/" + relative, file };
  });
  folderInput.value = "";
  const fileByPath = new Map(blobs.map(blob => [blob.path, blob.file]));
  const list = (await catalog(blobs, ({ file }) => URL.createObjectURL(file))).map(run => {
    const localFiles = Object.fromEntries(Object.keys(run.files).map(name =>
      [name, fileByPath.get(run.id + "/" + name)]));
    return { ...run, id: "local:" + run.id, localFiles, version: Object.values(run.files)[0] };
  });
  if (id !== localLoad) {
    for (const run of list) Object.values(run.files).forEach(url => URL.revokeObjectURL(url));
    return;
  }
  folderStatus.hidden = false;
  if (!list.length) {
    folderStatus.textContent = "В папке нет CSV с результатами. Выберите папку прогона или папку runs.";
    return;
  }
  const previous = localRuns;
  localRuns = list;
  if (page !== "index") {
    const match = list.find(run => run.id === linkedRun);
    const chosen = match || (page === "run" && list.length === 1 ? list[0] : null);
    if (!chosen && page === "run") {
      folderStatus.textContent = "Выберите папку одного прогона.";
      localRuns = previous;
      for (const run of list) Object.values(run.files).forEach(url => URL.revokeObjectURL(url));
      return;
    }
    linkedRun = chosen?.id || list.find(run => run.files["scaling_summary.csv"])?.id;
    const url = new URL(location.href);
    if (linkedRun) url.searchParams.set("run", linkedRun);
    else url.searchParams.delete("run");
    history.replaceState(null, "", url);
  }
  folderStatus.textContent = "Из папки загружено " + quantity(list.length, "прогон", "прогона", "прогонов") + ".";
  showRuns();
  for (const run of previous) {
    Object.values(run.files).forEach(url => URL.revokeObjectURL(url));
  }
}

async function syncRuns(announce = false) {
  if (syncing) return;
  syncing = true;
  if (refresh) refresh.disabled = true;
  if (announce) {
    syncStatus.textContent = "Обновление списка с GitHub…";
    syncStatus.hidden = false;
  }
  try {
    const options = { cache: "no-cache", signal: AbortSignal.timeout(15000) };
    const branch = await (await request(api + "/branches/main", options)).json();
    const { sha, commit } = branch.commit;
    if (revision !== sha) {
      const tree = await (await request(api + "/git/trees/" + commit.tree.sha + "?recursive=1", options)).json();
      if (tree.truncated) throw new Error("Incomplete run list");
      revision = sha;
      const origin = "https://raw.githubusercontent.com/" + repository + "/" + sha + "/";
      remoteRuns = await catalog(tree.tree.filter(entry => entry.type === "blob"), ({ path }) =>
        path.endsWith("/report.html") ? encodePath(path) : origin + encodePath(path));
      showRuns();
    }
    syncStatus.textContent = "Список обновлён.";
    syncStatus.hidden = !announce;
  } catch {
    syncStatus.textContent = remoteRuns.length || !archiveLoaded
      ? "Не удалось обновить список с GitHub. Показываем сохранённые прогоны."
      : "Не удалось обновить список с GitHub.";
    syncStatus.hidden = false;
  } finally {
    syncing = false;
    if (refresh) refresh.disabled = false;
  }
}

const scalingExplorer = page === "scaling" ? new ScalingExplorer(loadScalingRows, scalingRun) : null;
if (scalingExplorer) {
  get("scaling-run").addEventListener("change", event => {
    linkedRun = event.target.value;
    get("link-status").hidden = true;
    const url = new URL(location.href);
    url.searchParams.set("run", linkedRun);
    history.replaceState(null, "", url);
  });
}

if (page === "run") {
  for (const control of [get("reference"), ...kindControls]) {
    control.addEventListener("change", renderInteractive);
  }
  get("reset-results").addEventListener("click", () => {
    resetFacets(resultFacets);
    renderInteractive();
  });
  get("extended").addEventListener("change", () => {
    for (const name of ["model", "algorithm"]) {
      const details = Array.from(get(name + "-plots").children).find(node => node.className === "radar-details");
      if (details) details.open = true;
    }
    renderInteractive();
  });
  get("valid-only").addEventListener("change", renderInteractive);
  rate.addEventListener("change", () => {
    showRateDescription(visibleKind);
    for (const [name, entries] of Object.entries(visible)) {
      const title = get(name + "-bar-title");
      if (title) title.textContent = rateTitles[rate.value];
      get(name + "-bars")?.replaceChildren(...bars(entries, visibleKind));
    }
  });
  promptChoice.addEventListener("change", showPrompt);
}
if (archiveFilters) {
  const toggle = get("toggle-filters");
  toggle.addEventListener("click", () => {
    toggle.setAttribute("aria-expanded", String(toggle.getAttribute("aria-expanded") !== "true"));
  });
  const mobileSort = get("sort-column");
  for (const header of archiveSort) mobileSort.add(new Option(header.textContent.trim(), header.dataset.sort));
  mobileSort.addEventListener("change", () => {
    archiveSortKey = mobileSort.value;
    archiveSortDirection = archiveSortKey === "time" ? "descending" : "ascending";
    showArchive();
  });
  get("sort-direction").addEventListener("click", () => {
    archiveSortDirection = archiveSortDirection === "ascending" ? "descending" : "ascending";
    showArchive();
  });
  archiveFilters.addEventListener("submit", event => event.preventDefault());
  archiveFilters.addEventListener("input", event => {
    if (!event.target.closest(".facet")) showArchive();
  });
  archiveFilters.addEventListener("reset", () => requestAnimationFrame(() => {
    resetFacets(archiveFacets);
    showArchive();
  }));
  for (const header of archiveSort) {
    header.querySelector("button").addEventListener("click", () => {
      const key = header.dataset.sort;
      archiveSortDirection = key === archiveSortKey && archiveSortDirection === "ascending"
        || key !== archiveSortKey && key === "time" ? "descending" : "ascending";
      archiveSortKey = key;
      showArchive();
    });
  }
}
if (page === "run") {
  get("retry-run").addEventListener("click", () => {
    selectRun([...localRuns, ...remoteRuns].find(run => run.id === linkedRun));
  });
}
if (refresh) {
  refresh.addEventListener("click", () => syncRuns(true));
  refresh.hidden = false;
}
if (openFolder) {
  openFolder.hidden = !("webkitdirectory" in folderInput);
  openFolder.addEventListener("click", () => folderInput.click());
  folderInput.addEventListener("change", openLocalRuns);
}
if (page === "index") initPairSelection();
if (page === "compare") initComparison();

const catalogueData = request(catalogueFile).then(response => response.json()).catch(() => ({ files: [] }));
catalogueData
  .then(async ({ files }) => {
    if (revision) return;
    const list = await catalog(files.map(path => ({ path })));
    if (revision) return;
    remoteRuns = list;
    showRuns();
  })
  .catch(() => {
    if (!revision) showRuns();
  });
syncRuns();
setInterval(() => {
  if (!document.hidden) syncRuns();
}, 120000);
