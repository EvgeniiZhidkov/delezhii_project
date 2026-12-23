"use strict";

const scalingMetrics = {
  ef1_alpha: "Приближение к EF1",
  sw_ratio: "Суммарная эффективность",
  sd_ef1: "Доля дележей с SD-EF1",
  efx_alpha: "Приближение к EFX",
  efx: "Доля дележей с EFX",
  nw_ratio_lower: "MNW · нижняя оценка",
  nw_ratio: "MNW · средняя доля максимума",
  mnw: "MNW · доля дележей, достигших максимума",
  ef_alpha: "Приближение к EF",
  ef1: "Доля дележей с EF1",
  mms: "Доля дележей с MMS",
  po: "Доля Парето-оптимальных дележей (PO)",
};

const chartColors = ["#187c65", "#b74b27", "#3d5c9e", "#87547e", "#70601b", "#346f91"];
const linePatterns = [[], [7, 4], [2, 4], [9, 3, 2, 3]];

function scalingSlices(rows, variable, fixed) {
  const slices = groupBy(rows, row => row[fixed]);
  for (const [value, slice] of slices) {
    if (new Set(slice.map(row => row[variable])).size < 2) slices.delete(value);
  }
  return slices;
}

class ScalingPlot {
  constructor({ variable, fixed, symbol, preferred }) {
    this.variable = variable;
    this.fixed = fixed;
    this.preferred = preferred;
    this.panel = get("scaling-" + symbol);
    this.canvas = get("scaling-" + symbol + "-canvas");
    this.point = get("scaling-" + symbol + "-point");
    this.control = get(fixed === "n_items" ? "scaling-fixed-m" : "scaling-fixed-n");
    this.positions = [];
    const resize = new ResizeObserver(() => this.draw());
    resize.observe(this.canvas);
    this.control.addEventListener("change", () => this.updateSlice());
    this.canvas.addEventListener("pointermove", event => {
      if (event.pointerType !== "touch") this.inspectPointer(event);
    });
    this.canvas.addEventListener("pointerdown", event => this.inspectPointer(event));
    this.canvas.addEventListener("keydown", event => this.inspectKeyboard(event));
  }

  setData(slices, { kind, metric, methods, styles, intervals }) {
    this.slices = slices;
    this.panel.hidden = !this.slices.size;
    if (!this.slices.size) {
      this.positions = [];
      this.point.replaceChildren();
      return;
    }
    const values = [...this.slices.keys()].sort((a, b) => a - b);
    const selected = values.includes(Number(this.control.value)) ? this.control.value : String(this.preferred);
    fillSelect(this.control, values.map(value => [String(value), number.format(value)]), selected);
    this.kind = kind;
    this.metric = metric;
    this.methods = methods;
    this.styles = styles;
    this.intervals = intervals;
    this.updateSlice();
  }

  updateSlice() {
    const rows = this.slices.get(Number(this.control.value));
    const previous = this.positions[this.index];
    this.positions = [...new Set(rows.map(row => row[this.variable]))].sort((a, b) => a - b);
    const index = this.positions.indexOf(previous);
    const center = this.positions.indexOf(this.variable === "n_agents" ? 5 : 15);
    this.index = index >= 0 ? index : Math.max(center, 0);
    const byMethod = groupBy(rows.filter(row => row.metric === this.metric), row => row.method);
    this.series = this.methods.map(method => ({
      method,
      ...this.styles.get(method),
      points: new Map((byMethod.get(method) || []).map(row => [row[this.variable], row])),
    }));
    this.showPoint();
    this.draw();
  }

  inspectPointer(event) {
    if (!this.positions.length || !this.project) return;
    const position = event.clientX - this.canvas.getBoundingClientRect().left;
    const index = this.positions.reduce((closest, value, i, positions) =>
      Math.abs(this.project(value) - position) < Math.abs(this.project(positions[closest]) - position)
        ? i : closest, 0);
    this.inspect(index);
  }

  inspectKeyboard(event) {
    const index = {
      ArrowLeft: this.index - 1,
      ArrowRight: this.index + 1,
      Home: 0,
      End: this.positions.length - 1,
    }[event.key];
    if (index === undefined || !this.positions.length) return;
    event.preventDefault();
    this.inspect(index);
  }

  inspect(index) {
    const nearest = Math.max(0, Math.min(this.positions.length - 1, index));
    if (nearest === this.index) return;
    this.index = nearest;
    this.showPoint();
    this.draw();
  }

  showPoint() {
    const coordinate = this.positions[this.index];
    const fixed = this.control.value;
    const size = this.variable === "n_agents" ? coordinate + " × " + fixed : fixed + " × " + coordinate;
    const title = element("p", size, "scaling-point-size");
    if (!this.series.length) {
      this.point.replaceChildren(title, element("p", "Выберите методы в легенде.", "chart-note"));
      return;
    }
    const table = element("table");
    const header = table.createTHead().insertRow();
    const labels = ["Метод", "Среднее", ...(this.intervals ? ["95%-й интервал"] : []), "С оценкой / всего"];
    for (const label of labels) {
      const cell = element("th", label);
      cell.scope = "col";
      header.append(cell);
    }
    const body = table.createTBody();
    for (const series of this.series) {
      const row = series.points.get(coordinate);
      const name = element("th");
      name.scope = "row";
      name.style.color = series.color;
      name.append(algorithmButton(series.method, this.kind) || element("span", series.method));
      const cells = [rateLabel(row?.mean ?? null)];
      if (this.intervals) {
        cells.push(row?.low != null && row?.high != null
          ? rateLabel(row.low) + " – " + rateLabel(row.high) : "—");
      }
      cells.push(row?.n_expected != null
        ? number.format(row.n_defined ?? 0) + " / " + number.format(row.n_expected) : "—");
      body.insertRow().append(name, ...cells.map(value => element("td", value)));
    }
    const scroll = element("div", undefined, "table-scroll");
    scroll.append(table);
    this.point.replaceChildren(title, scroll);
  }

  draw() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    this.project = null;
    if (!width || !height || !this.positions.length) return;
    const scale = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(width * scale);
    this.canvas.height = Math.round(height * scale);
    const ctx = this.canvas.getContext("2d");
    ctx.scale(scale, scale);
    const left = 48;
    const right = width - 23;
    const top = 16;
    const bottom = height - 30;
    const min = this.positions[0];
    const max = this.positions.at(-1);
    const x = value => left + (value - min) / (max - min) * (right - left);
    const y = value => bottom - value * (bottom - top);
    this.project = x;
    const focus = this.positions[this.index];
    ctx.fillStyle = "#e9f2eb";
    ctx.fillRect(x(focus) - 7, top, 14, bottom - top);
    ctx.font = "12px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    ctx.fillStyle = "#54685e";
    ctx.strokeStyle = "#d9e3db";
    for (const value of [0, 0.25, 0.5, 0.75, 1]) {
      const level = y(value);
      ctx.beginPath();
      ctx.moveTo(left, level);
      ctx.lineTo(right, level);
      ctx.stroke();
      ctx.fillText(rateLabel(value), left - 7, level);
    }

    ctx.textAlign = "center";
    let lastTick = -Infinity;
    for (const value of this.positions) {
      const position = x(value);
      if (value !== focus && (position - lastTick < 25 || Math.abs(position - x(focus)) < 25)) continue;
      ctx.fillStyle = value === focus ? "#173d2b" : "#54685e";
      ctx.fillText(number.format(value), position, bottom + 16);
      lastTick = position;
    }

    for (const series of this.series) this.drawSeries(ctx, series, x, y, focus);
    if (!this.series.some(series => [...series.points.values()].some(row => row.mean !== null))) {
      ctx.fillStyle = "#54685e";
      ctx.fillText("Нет значений для этой выборки", (left + right) / 2, (top + bottom) / 2);
    }
  }

  drawSeries(ctx, series, x, y, focus) {
    ctx.strokeStyle = ctx.fillStyle = series.color;
    ctx.lineWidth = 2;
    ctx.setLineDash(series.dash);
    ctx.beginPath();
    let connected = false;
    for (const value of this.positions) {
      const mean = series.points.get(value)?.mean;
      if (mean == null) {
        connected = false;
        continue;
      }
      if (connected) ctx.lineTo(x(value), y(mean));
      else ctx.moveTo(x(value), y(mean));
      connected = true;
    }
    ctx.stroke();
    ctx.setLineDash([]);
    for (const [value, row] of series.points) {
      if (row.mean === null) continue;
      const px = x(value);
      const py = y(row.mean);
      if (this.intervals && row.low !== null && row.high !== null && row.high > row.low) {
        const low = y(row.low);
        const high = y(row.high);
        ctx.globalAlpha = 0.6;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, low);
        ctx.lineTo(px, high);
        ctx.moveTo(px - 3, low);
        ctx.lineTo(px + 3, low);
        ctx.moveTo(px - 3, high);
        ctx.lineTo(px + 3, high);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
      ctx.beginPath();
      ctx.arc(px, py, value === focus ? 5 : 3.2, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.strokeStyle = series.color;
    }
  }
}

class ScalingExplorer {
  constructor(load, defaultRun) {
    this.load = load;
    this.defaultRun = defaultRun;
    this.runs = [];
    this.run = get("scaling-run");
    this.kind = get("scaling-kind");
    this.metric = get("scaling-metric");
    this.intervals = get("scaling-intervals");
    this.status = get("scaling-status");
    this.legend = get("scaling-legend");
    this.panels = get("scaling-interactive");
    this.generation = 0;
    this.plots = [
      new ScalingPlot({ variable: "n_agents", fixed: "n_items", symbol: "n", preferred: 15 }),
      new ScalingPlot({ variable: "n_items", fixed: "n_agents", symbol: "m", preferred: 5 }),
    ];
    this.run.addEventListener("change", () => this.selectRun(this.run.value));
    for (const control of [this.kind, this.metric, this.intervals]) {
      control.addEventListener("change", () => this.render());
    }
  }

  setRuns(runs, requested) {
    this.runs = runs.filter(run => run.files["scaling_summary.csv"]);
    const preferred = requested || this.run.value || this.defaultRun;
    fillSelect(this.run, this.runs.map(run => [run.id, (run.id.startsWith("local:") ? "С компьютера · " : "") + datedRunLabel(run)]), preferred);
    if (requested && !this.runs.some(run => run.id === requested)) this.run.selectedIndex = -1;
    this.run.disabled = !this.runs.length;
    this.selectRun(this.run.value);
  }

  async selectRun(id) {
    const run = this.runs.find(candidate => candidate.id === id);
    if (run && this.active?.id === run.id && this.active.version === run.version) return;
    this.active = run;
    const generation = ++this.generation;
    this.panels.hidden = this.legend.hidden = true;
    this.kind.disabled = this.metric.disabled = this.intervals.disabled = true;
    fillSelect(this.kind, []);
    if (!run) {
      this.status.textContent = "Нет прогонов с данными по размерам.";
      return;
    }
    this.run.value = run.id;
    this.status.textContent = "Загрузка графиков…";
    try {
      const rows = await this.load(run);
      if (generation !== this.generation) return;
      this.rows = rows.map(row => ({
        ...row,
        ...Object.fromEntries(["n_agents", "n_items", "mean", "low", "high", "n_defined", "n_expected"]
          .map(key => [key, numeric(row[key])])),
      })).filter(row => row.method && Object.hasOwn(kinds, row.kind) &&
        row.n_agents > 0 && row.n_items > 0 && Object.hasOwn(scalingMetrics, row.metric));
      if (!this.rows.length) throw new Error("Empty scaling summary");
      this.hidden = new Set();
      this.styles = new Map([...new Set(this.rows.map(row => row.method))].map((method, index) => [
        method, { color: chartColors[index % chartColors.length], dash: linePatterns[index % linePatterns.length] },
      ]));
      const domains = Object.entries(kinds).filter(([kind]) => this.rows.some(row => row.kind === kind));
      fillSelect(this.kind, domains, this.savedKind || "goods");
      this.kind.disabled = domains.length === 1;
      this.render();
    } catch {
      if (generation !== this.generation) return;
      this.active = undefined;
      this.status.textContent = "Не удалось загрузить данные. Выберите другой прогон или обновите список.";
    }
  }

  render() {
    const kind = this.kind.value;
    if (!kind) return;
    this.savedKind = kind;
    const rows = this.rows.filter(row => row.kind === kind);
    const available = Object.entries(scalingMetrics).filter(([metric]) =>
      rows.some(row => row.metric === metric && row.mean !== null));
    fillSelect(this.metric, available, this.metric.value || "ef1_alpha");
    const selected = this.metric.value;
    const methods = [...new Set(rows.filter(row => row.metric === selected && row.mean !== null).map(row => row.method))];
    const visible = methods.filter(method => !this.hidden.has(method));
    for (const row of rows) {
      if (row.low === row.high) row.low = row.high = null;
    }
    const hasIntervals = rows.some(row => row.metric === selected && row.low !== null && row.high !== null);
    const slices = this.plots.map(plot => scalingSlices(rows, plot.variable, plot.fixed));
    const canPlot = Boolean(selected) && slices.some(slice => slice.size);
    this.panels.hidden = this.legend.hidden = !canPlot;
    this.plots.forEach((plot, index) => plot.setData(slices[index], {
      kind,
      metric: selected,
      methods: visible,
      styles: this.styles,
      intervals: this.intervals.checked && hasIntervals,
    }));
    this.metric.disabled = !canPlot || available.length < 2;
    this.intervals.disabled = !canPlot || !hasIntervals;
    if (!canPlot) {
      this.status.textContent = "Для графика нужны хотя бы два размера с одинаковым числом участников или предметов. Выберите другой прогон.";
      return;
    }
    const sizes = scalingCounts(rows);
    const count = [...sizes.values()].reduce((total, value) => total + value, 0);
    this.status.textContent = quantity(count, "матрица", "матрицы", "матриц") + " · "
      + quantity(sizes.size, "размер", "размера", "размеров");
    this.renderLegend(methods);
  }

  renderLegend(methods) {
    const key = JSON.stringify([this.kind.value, methods]);
    if (this.legendKey !== key) {
      this.legend.replaceChildren(...methods.map(method => {
        const item = element("div", undefined, "series-item");
        const button = element("button", method, "series-toggle");
        button.type = "button";
        button.addEventListener("click", () => {
          if (this.hidden.has(method)) this.hidden.delete(method);
          else this.hidden.add(method);
          this.render();
        });
        item.append(button);
        const info = algorithmButton(method, this.kind.value, { icon: true });
        if (info) item.append(info);
        return item;
      }));
      this.legendKey = key;
    }
    methods.forEach((method, i) => {
      const button = this.legend.children[i].firstElementChild;
      button.style.setProperty("--series-color", this.styles.get(method).color);
      button.setAttribute("aria-pressed", String(!this.hidden.has(method)));
    });
  }
}
