"use strict";

// The selection belongs to the archive, independent of the currently visible rows.
const pickedRuns = new Set();
function pairCheckbox(run) {
  const box = element("input", undefined, "pick-run");
  box.type = "checkbox";
  box.setAttribute("aria-label", "Сравнить · " + datedRunLabel(run));
  const label = element("label", undefined, "pick-target");
  label.append(box);
  return label;
}

function updatePairSelection(runs) {
  const byId = new Map(runs.map(run => [run.id, run]));
  for (const id of pickedRuns) if (!byId.has(id)) pickedRuns.delete(id);
  rememberArchive();
  const count = pickedRuns.size;
  get("pair-actions").hidden = !runs.length;
  get("pair-count").textContent = count ? "Выбрано " + count + " из 2" : "Выберите два прогона";
  get("pair-clear").hidden = !count;
  get("pair-start").disabled = count !== 2;
  for (const box of archiveRows.querySelectorAll(".pick-run")) {
    box.checked = pickedRuns.has(box.closest("tr").dataset.run);
    box.disabled = count === 2 && !box.checked;
  }
  const picked = get("pair-picked");
  picked.hidden = !count;
  picked.replaceChildren(...[...pickedRuns].map(id => {
    const run = byId.get(id);
    const item = element("li");
    const remove = element("button", "Убрать");
    remove.type = "button";
    remove.setAttribute("aria-label", "Убрать из сравнения · " + datedRunLabel(run));
    remove.addEventListener("click", () => {
      pickedRuns.delete(id);
      updatePairSelection(runs);
    });
    item.append(datedRunLabel(run), remove);
    return item;
  }));
}

function initPairSelection() {
  archiveRows.addEventListener("change", event => {
    if (!event.target.matches(".pick-run")) return;
    const id = event.target.closest("tr").dataset.run;
    if (event.target.checked && pickedRuns.size < 2) pickedRuns.add(id);
    else pickedRuns.delete(id);
    updatePairSelection([...localRuns, ...remoteRuns]);
  });
  get("pair-clear").addEventListener("click", () => {
    pickedRuns.clear();
    updatePairSelection([...localRuns, ...remoteRuns]);
  });
  get("pair-start").addEventListener("click", () => {
    const [first, second] = pickedRuns;
    const url = new URL("compare.html", location.href);
    url.searchParams.set("run", first);
    url.searchParams.set("other", second);
    if ([first, second].some(id => id.startsWith("local:"))) window.open(url, "_blank");
    else location.assign(url);
  });
}

const pairSides = ["a", "b"];
const pairControls = { "pair-a": "run", "pair-b": "other", "pair-kind": "kind",
  "method-a": "firstMethod", "method-b": "secondMethod", "pair-size": "size",
  "pair-mode": "sample", "pair-denominator": "answers", "pair-group": "group", "pair-metric": "metric" };
const pairMetrics = {
  valid: "Формат", gap: "Разрыв с EF1-opt",
  ef1: "EF1", efx: "EFX", sd_ef1: "SD-EF1", efx_sd_ef1: "EFX и SD-EF1",
  all_fair: "Все три", po: "Парето-оптимальность", mms: "Гарантированная доля (MMS)", sw_ratio: "Эффективность (SW)",
  nw_ratio: "Средняя доля максимума по Нэшу", mnw: "Доля дележей, достигших максимума (MNW)",
  ef1_alpha: "Приближение к EF1", efx_alpha: "Приближение к EFX",
};
let comparisonRuns = [];
let pairData = [];
let pairGeneration = 0;
let pairVersion = "";
let pairFilters = new URLSearchParams(location.search);

function saveComparison() {
  const url = new URL(location.href);
  for (const [id, key] of Object.entries(pairControls)) {
    const control = get(id);
    if (control.value && !control.closest("[hidden]")) url.searchParams.set(key, control.value);
    else url.searchParams.delete(key);
  }
  history.replaceState(null, "", url);
}

function showComparisonOptions(runs) {
  comparisonRuns = [...runs].sort(compareArchiveRuns);
  const choices = comparisonRuns.map(run => {
    const source = run.id.startsWith("local:") ? "С компьютера · " : "";
    return [run.id, source + datedRunLabel(run)];
  });
  const query = new URLSearchParams(location.search);
  for (const side of pairSides) {
    const select = get("pair-" + side);
    const id = query.get(pairControls[select.id]);
    fillSelect(select, [["", "Выберите прогон"], ...choices], id || "");
    if (id && !select.value) select.add(new Option("Прогон недоступен", id, true, true));
    select.disabled = !runs.length;
  }
  loadComparison();
}

async function matrixWeights(url) {
  if (!url) return null;
  try {
    const weights = new Map();
    for (const line of (await (await request(url)).text()).split(/\r?\n/)) {
      if (!line.trim()) continue;
      const row = JSON.parse(line);
      if (!Array.isArray(row.weights)) continue;
      const key = instanceKey({ ...row, base_id: String(row.base_id) });
      const value = JSON.stringify(row.weights);
      if (weights.has(key) && weights.get(key) !== value) return null;
      weights.set(key, value);
    }
    return weights;
  } catch {
    return null;
  }
}

async function comparisonData(run) {
  const files = run.files;
  const raw = files[scoresFile(files)];
  const counterexamples = files["no_efx_chores.csv"];
  const summary = !raw && !counterexamples;
  const [scores, manifest, details, weights] = await Promise.all([
    fetchCsv(raw || counterexamples || files["scaling_summary.csv"]),
    optionalJson(files["manifest.json"]), optionalJson(files["model_details.json"]),
    matrixWeights(files["allocations.jsonl"]),
  ]);
  const rows = summary ? scores : scoredRows(raw ? scores : scores.map(row => ({
    ...row, kind: "chores", group: "no_efx", base_id: "0",
  })));
  if (!rows.length) throw new Error("Empty run");
  return { rows, summary, weights, ...modelMetadata(manifest, details) };
}

async function loadComparison() {
  const ids = pairSides.map(side => get("pair-" + side).value);
  const selected = ids.map(id => comparisonRuns.find(run => run.id === id));
  const version = JSON.stringify(selected.map((run, i) => [ids[i], run?.version]));
  if (version === pairVersion) return;
  pairVersion = version;
  const generation = ++pairGeneration;
  const status = get("pair-status");
  get("pair-results").hidden = get("pair-retry").hidden = true;
  pairSides.forEach((side, i) => {
    const link = get("open-" + side);
    get("method-" + side).parentElement.hidden = true;
    link.hidden = !selected[i];
    get("info-" + side).textContent = selected[i] ? datedRunLabel(selected[i]) : "";
    if (selected[i]) {
      link.removeAttribute("target");
      link.removeAttribute("rel");
      setRunLink(link, ids[i], "run.html");
    }
  });
  if (ids.some((id, i) => id && !selected[i])) {
    status.textContent = "Не удалось найти прогон. Выберите другой или откройте локальные файлы заново через архив.";
    return;
  }
  if (!ids.every(Boolean) || ids[0] === ids[1]) {
    status.textContent = "Выберите два разных прогона для сравнения.";
    return;
  }
  status.textContent = "Загружаем результаты двух прогонов…";
  try {
    const data = await Promise.all(selected.map(comparisonData));
    if (generation !== pairGeneration) return;
    pairData = data;
    const common = Object.entries(kinds).filter(([kind]) =>
      data.every(item => item.rows.some(row => row.kind === kind)));
    if (!common.length) {
      status.textContent = "В одном прогоне есть только блага, в другом — только обязанности. Выберите прогоны с общей постановкой.";
      return;
    }
    status.textContent = "";
    get("pair-results").hidden = false;
    fillSelect(get("pair-kind"), common, pairFilters.get("kind") || get("pair-kind").value);
    get("pair-kind").disabled = common.length === 1;
    updatePairMethods();
    pairFilters = new URLSearchParams();
  } catch {
    if (generation !== pairGeneration) return;
    status.textContent = "Не удалось загрузить результаты. Проверьте доступность файлов прогонов.";
    get("pair-retry").hidden = false;
  }
}

function updatePairMethods() {
  const kind = get("pair-kind").value;
  pairSides.forEach((side, i) => {
    const data = pairData[i];
    const rows = data.rows.filter(row => row.kind === kind);
    const methods = [...groupBy(rows, row => row.method)].map(([method, entries]) =>
      [method, entries[0].source === "model" && modelName(method, data) ? modelLabel(method, data) : method]);
    const preferred = rows.find(row => row.source === "model")?.method ||
      rows.find(row => row.method === "Round-Robin")?.method || methods[0][0];
    const control = get("method-" + side);
    const saved = pairFilters.get(pairControls[control.id]) || control.value;
    fillSelect(control, methods, methods.some(([key]) => key === saved) ? saved : preferred);
    control.parentElement.hidden = false;
  });
  updatePairFilters();
}

function selectedRows() {
  return pairData.map((data, i) => data.rows.filter(row => row.kind === get("pair-kind").value
    && row.method === get("method-" + pairSides[i]).value));
}

function updatePairFilters() {
  const rows = selectedRows().flat();
  for (const [field, key, label] of [["size", "setting", "Все размеры"], ["group", "group", "Все типы оценок"]]) {
    const control = get("pair-" + field);
    const choices = [...new Set(rows.map(row => row[key]).filter(Boolean))].sort(compareNames);
    const disabled = field === "group" && pairData.some(data => data.summary);
    fillSelect(control, [["", label], ...choices.map(value => [value, groupLabels[value] || value])],
      disabled ? "" : pairFilters.get(field) || control.value);
    control.disabled = disabled || !choices.length;
  }
  renderComparison();
}

function pairStats(rows, data, size = get("pair-size").value) {
  if (!data.summary) {
    const stats = summarize(rows, data, get("pair-denominator").value === "valid")[0];
    if (!stats) return { count: 0, values: {}, defined: {} };
    if (get("pair-mode").value === "all" && rows[0].source === "reference") {
      const group = get("pair-group").value;
      const pool = data.rows.filter(row => row.kind === rows[0].kind &&
        (!group || row.group === group) && (!size || row.setting === size));
      stats.count = new Set(pool.map(instanceKey)).size;
    }
    return stats;
  }
  // Old archives only publish means per size. Never infer joint rates from marginal ones.
  const values = {}, defined = {};
  for (const [key, entries] of groupBy(rows, row => row.metric)) {
    let sum = 0, count = 0;
    for (const entry of entries) {
      const weight = numeric(entry.n_defined);
      const mean = numeric(entry.mean);
      if (!weight || mean === null) continue;
      sum += weight * mean;
      count += weight;
    }
    defined[key] = count;
    if (count) values[key] = sum / count;
  }
  return { count: [...scalingCounts(rows).values()].reduce((a, b) => a + b, 0), values, defined };
}

function sharedMatrices(rows, data) {
  const hasIds = rows.every(subset => subset.every(row => row.matrix_id));
  const keyed = rows.map((subset, i) => subset.map(row => ({
    ...row, identity: hasIds ? row.setting + "/" + row.matrix_id : data[i].weights?.get(instanceKey(row)),
  })));
  const sets = keyed.map(subset => new Set(subset.map(row => row.identity)));
  if (sets.some(set => set.has(undefined))) return null;
  const shared = new Set([...sets[0]].filter(id => sets[1].has(id)));
  // Collapse duplicate matrices into repeats even if the group or base index differs.
  return keyed.map(subset => subset.filter(row => shared.has(row.identity))
    .map(row => ({ ...row, base_id: row.identity, group: "" })));
}

// Shared inputs may still have missing scores on one side. Intersect separately
// for every metric after reducing repeats, including in the per-size table.
function pairedStats(rows, validOnly) {
  const [first, second] = rows.map(subset => instanceScores(subset, validOnly));
  const result = [first, second].map(side => ({ count: side.size, values: {}, defined: {}, available: {} }));
  for (const key of Object.keys(pairMetrics)) {
    const sums = [0, 0];
    let count = 0;
    for (const [id, left] of first) {
      const right = second.get(id);
      if (left[key] != null || right?.[key] != null) result[0].available[key] = true;
      if (left[key] == null || right?.[key] == null) continue;
      sums[0] += left[key];
      sums[1] += right[key];
      count++;
    }
    result.forEach((side, i) => {
      side.defined[key] = count;
      side.values[key] = count ? sums[i] / count : null;
    });
  }
  return result;
}

function pairHeader(table, title) {
  table.replaceChildren();
  const header = table.createTHead().insertRow();
  for (const name of [title, "Первый", "Второй", "Разница"]) {
    const th = element("th", name);
    th.scope = "col";
    header.append(th);
  }
  return table.createTBody();
}

function pairRow(body, label, stats, key) {
  const values = stats.map(item => item.values[key] ?? null);
  const row = body.insertRow();
  const th = element("th", label);
  th.scope = "row";
  row.append(th);
  for (const value of values) row.append(element("td", value === null ? "—" : key === "gap" ? number.format(value) : rateLabel(value)));
  stats.forEach((item, index) => {
    if (item.count) row.cells[index + 1].append(element("small", coverage(item, key)));
  });
  const delta = values.includes(null) ? null : Math.round((values[1] - values[0]) * (key === "gap" ? 100 : 1000)) / (key === "gap" ? 100 : 10);
  row.append(element("td", delta === null ? "—" : (delta > 0 ? "+" : "") + number.format(delta) + (key === "gap" ? " балл." : " п. п.")));
}

function renderComparison() {
  const size = get("pair-size").value, group = get("pair-group").value;
  const selected = selectedRows().map(scores => scores.filter(row =>
    (!size || row.setting === size) && (!group || row.group === group)));
  const shared = sharedMatrices(selected, pairData);
  const paired = get("pair-mode").value === "shared";
  const unavailable = get("pair-denominator").value === "valid" && pairData.some(data => data.summary);
  const rows = unavailable ? [[], []] : paired ? (shared ?? [[], []]) : selected;
  const compare = (subsets, setting) => paired
    ? pairedStats(subsets, get("pair-denominator").value === "valid")
    : subsets.map((subset, i) => pairStats(subset, pairData[i], setting));
  const stats = compare(rows, size);
  const empty = stats.some(item => !item.count);
  get("pair-tables").hidden = empty;
  get("pair-sample").textContent = "Матриц в первом прогоне — " + stats[0].count + ", во втором — " + stats[1].count + ".";
  get("pair-overlap").textContent = unavailable ? "В архивной сводке нет отдельных ответов для проверки формата."
    : !shared ? "Для части матриц нет исходных оценок или их контрольных сумм. Проверить совпадение нельзя."
    : !shared[0].length ? "При этих фильтрах общих матриц нет."
    : "Общих матриц с одинаковыми оценками — " + new Set(shared[0].map(instanceKey)).size +
      (paired ? ". Для каждой метрики берём только пары, где есть обе оценки." : ". Учитываем все выбранные матрицы.");
  if (empty) {
    saveComparison();
    return;
  }
  const metricsBody = pairHeader(get("pair-metrics"), "Метрика");
  const options = Object.entries(pairMetrics).filter(([key]) => stats.some(item => item.values[key] != null || item.available?.[key]));
  for (const [key, label] of options) pairRow(metricsBody, label, stats, key);
  const metric = get("pair-metric");
  fillSelect(metric, options, pairFilters.get("metric") || metric.value);
  const sizeBody = pairHeader(get("pair-sizes"), "Размер");
  const sizes = [...new Set(rows.flat().map(row => row.setting))].sort(compareNames);
  for (const setting of sizes) {
    const bySize = compare(rows.map(subset => subset.filter(row => row.setting === setting)), setting);
    pairRow(sizeBody, setting, bySize, metric.value);
  }
  get("pair-note").textContent = (paired ? "Под значениями указано число полных пар из всех общих матриц. " : "Под значениями указано число матриц с оценкой из общего числа матриц. ") + "«Все три» означает одновременное выполнение EF1, EFX и SD-EF1." +
    (pairData.some(data => data.summary) ? " Для архивной сводки средние по размерам взвешены по числу доступных оценок. Разбивка по типам оценок недоступна." : "");
  saveComparison();
}

function initComparison() {
  for (const id of ["pair-mode", "pair-denominator"]) {
    const saved = pairFilters.get(pairControls[id]);
    if ([...get(id).options].some(option => option.value === saved)) get(id).value = saved;
  }
  for (const side of pairSides) {
    get("pair-" + side).addEventListener("change", () => {
      get("method-" + side).replaceChildren();
      pairFilters = new URLSearchParams();
      saveComparison();
      loadComparison();
    });
    get("method-" + side).addEventListener("change", updatePairFilters);
  }
  get("pair-kind").addEventListener("change", updatePairMethods);
  for (const id of ["pair-size", "pair-group", "pair-metric", "pair-mode", "pair-denominator"]) {
    get(id).addEventListener("change", renderComparison);
  }
  get("pair-retry").addEventListener("click", () => {
    pairVersion = "";
    loadComparison();
  });
}
