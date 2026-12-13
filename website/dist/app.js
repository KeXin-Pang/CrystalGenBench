"use strict";

const { methods, model_metadata: modelMetadata, dataset } = window.CRYSTALGENBENCH;
const methodById = new Map(methods.map(method => [method.id, method]));
const learnedMethods = methods.filter(method => method.kind === "learned");
const count = new Intl.NumberFormat("en", { maximumFractionDigits: 0 });
const percent = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const rate = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const decimal = digits => value => value.toFixed(digits);
const hours = seconds => (seconds / 3600).toFixed(2);
const find = id => document.getElementById(id);

const metrics = {
  YESID: {
    label: "YESID",
    unit: "Diversity-weighted synthesis-supported prototype classes per hour",
    format: decimal(2),
  },
  Y: { label: "Y (%)", detail: "Material yield", format: percent.format },
  I: { label: "I (%)", detail: "Innovation", format: percent.format },
  D: { label: "D", detail: "Diversity", format: decimal(4) },
  S: { label: "S (%)", detail: "Prototype synthesis support", format: percent.format },
  E: { label: "E (req/h)", detail: "Request throughput (req/h)", format: rate.format },
  N: { label: "Qualified new", detail: "Qualified new materials", format: count.format },
  T: { label: "Thermo pass", detail: "Thermodynamic pass", format: count.format },
  TD: { label: "Joint pass", detail: "Joint physical pass", format: count.format },
  TD_over_T: { label: "TD / T (%)", detail: "Dynamical pass among T", format: percent.format },
  n1: { label: "N₁ materials", format: count.format },
  n2: { label: "N₂ materials", format: count.format },
  P: { label: "New prototypes", format: count.format },
  P_syn: { label: "Supported prototypes", format: count.format },
  n1_synthesis_fraction: { label: "N₁ pass (%)", detail: "N₁ predicted synthesis pass", format: percent.format },
  n2_synthesis_fraction: { label: "N₂ pass (%)", detail: "N₂ predicted synthesis pass", format: percent.format },
  B_elem: { label: "B elem.", detail: "Effective element count", format: decimal(2) },
  B_SG: { label: "B space groups", detail: "Effective space groups", format: decimal(2) },
  B_atom: { label: "B atom counts", detail: "Effective primitive-cell sizes", format: decimal(2) },
  B_comp: { label: "B components", detail: "Effective component counts", format: decimal(2) },
  YE: { label: "YE (mat./h)", detail: "Qualified materials/h", format: rate.format },
  YIE: { label: "YIE (classes/h)", detail: "New prototypes/h", format: rate.format },
  P_syn_per_hour: { label: "Supported/h", detail: "Supported prototypes/h", format: rate.format },
  t_gen_h: { label: "Generate (h)", detail: "Generation time (h)", format: decimal(3), lower: true },
  relaxation_seconds: { label: "Relax (h)", detail: "Relaxation time (h)", format: hours, lower: true },
  hull_seconds: { label: "Hull (s)", detail: "Convex-hull calculation (s)", format: decimal(1), lower: true },
  phonon_seconds: { label: "Phonons (h)", detail: "Phonons incl. Γ (h)", format: hours, lower: true },
  n1_seconds: { label: "N₁ match (s)", format: decimal(1), lower: true },
  n2_seconds: { label: "N₂ checks (s)", detail: "N₂, prototypes and sensitivity (s)", format: decimal(1), lower: true },
  diversity_seconds: { label: "Diversity (s)", format: decimal(1), lower: true },
  synthesis_seconds: { label: "Synthesis (s)", format: decimal(1), lower: true },
  other_evaluation_seconds: { label: "Other evaluation (s)", format: decimal(1), lower: true },
  t_eval_h: { label: "Evaluate (h)", detail: "Evaluation time (h)", format: decimal(2), lower: true },
  t_h: { label: "Total (h)", detail: "Total active time (h)", format: decimal(2), lower: true },
};
const views = {
  YESID: { label: "YESID", columns: ["YESID", "Y", "E", "S", "I", "D"] },
  Y: { label: "Yield", columns: ["Y", "N", "T", "TD", "TD_over_T"] },
  E: { label: "Efficiency", columns: ["E", "t_h", "t_gen_h", "relaxation_seconds", "phonon_seconds", "n1_seconds", "t_eval_h"] },
  S: { label: "Synthesizability", columns: ["S", "P_syn", "P", "n1_synthesis_fraction", "n2_synthesis_fraction"] },
  I: { label: "Innovation", columns: ["I", "N", "n1", "n2", "P"] },
  D: { label: "Diversity", columns: ["D", "B_elem", "B_SG", "B_atom", "B_comp"] },
};
const metricColors = ["#440154", "#46327e", "#365c8d", "#277f8e", "#1fa187", "#4ac16d", "#a0da39", "#fde725"];
const metricRanges = Object.fromEntries(Object.keys(metrics).map(key => {
  const values = methods.map(method => method[key]);
  return [key, [Math.min(...values), Math.max(...values)]];
}));
const state = { view: "YESID", metric: "YESID", ascending: false, inspected: null };

function escapeHtml(value) {
  const symbols = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  return String(value).replace(/[&<>"']/g, character => symbols[character]);
}

function methodButton(method) {
  return `<button class="method-button" type="button" data-method="${escapeHtml(method.id)}">${escapeHtml(method.name)}</button>`;
}

function renderOverview() {
  const ranking = [...methods].sort((a, b) => b.YESID - a.YESID || a.name.localeCompare(b.name));
  const columns = [...views.YESID.columns, "t_h"];
  find("overview-ranking-head").innerHTML = `<tr>
    <th class="rank-col" scope="col">Rank</th>
    <th class="overview-method" scope="col">Method</th>
    ${columns.map(key => {
      const metric = metrics[key];
      const description = metric.unit || metric.detail;
      return `<th scope="col" title="${escapeHtml(description)}"${key === "YESID" ? ' aria-sort="descending"' : ""}>${metric.label}</th>`;
    }).join("")}
  </tr>`;
  find("overview-yesid").innerHTML = ranking.map((method, index) => `<tr class="${method.kind === "conventional" ? "overview-baseline" : ""}">
    <td class="rank-col">${index + 1}</td>
    <th scope="row">${escapeHtml(method.name)}</th>
    ${columns.map(key => `<td${key === "YESID" ? ' class="overview-score"' : ""}>${metrics[key].format(method[key])}</td>`).join("")}
  </tr>`).join("");
}

function renderMetricPicker() {
  const colors = metricColors.map(color => `color-mix(in srgb, ${color} var(--metric-tint), white)`);
  find("ranking-color-scale").style.background = `linear-gradient(to right, ${colors.join(", ")})`;
  for (const [key, view] of Object.entries(views)) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.metric = key;
    button.textContent = view.label;
    button.setAttribute("aria-pressed", String(state.view === key));
    button.addEventListener("click", () => selectView(key));
    find("metric-picker").append(button);
  }
}

function selectView(key) {
  state.view = key;
  state.metric = key;
  state.ascending = Boolean(metrics[key].lower);
  for (const button of find("metric-picker").children) {
    button.setAttribute("aria-pressed", String(button.dataset.metric === key));
  }
  renderLeaderboard();
}

function renderLeaderboard() {
  const search = find("model-search").value.trim().toLowerCase();
  const family = find("family-filter").value;
  const selected = state.metric;
  const metricColumns = views[state.view].columns;
  const showFamily = state.view === "YESID";
  const lower = Boolean(metrics[selected].lower);
  const bestFirst = lower ? 1 : -1;
  const viewOrder = state.ascending ? 1 : -1;
  const allSorted = [...methods].sort((a, b) => (a[selected] - b[selected]) * bestFirst || a.name.localeCompare(b.name));
  const rank = new Map(allSorted.map((method, index) => [method.id, index + 1]));
  const sorted = viewOrder === bestFirst ? allSorted : [...allSorted].reverse();
  const visible = sorted.filter(method => {
    const searchable = `${method.name} ${method.family} ${method.id === "tcs" ? "substitution relaxation baseline" : ""}`;
    return (!family || method.family === family) && searchable.toLowerCase().includes(search);
  });
  const focusColumn = document.activeElement?.dataset?.sort;

  find("ranking-head").innerHTML = `<tr>
    <th class="rank-col" scope="col">Rank</th>
    <th class="method-col" scope="col">Method</th>
    ${showFamily ? '<th class="paradigm-col" scope="col">Paradigm</th>' : ""}
    ${metricColumns.map(key => {
      const active = key === selected;
      const direction = state.ascending ? "ascending" : "descending";
      const description = metrics[key].unit || metrics[key].detail;
      const title = description ? ` title="${escapeHtml(description)}"` : "";
      return `<th scope="col" class="metric-col ${active ? "metric-active" : ""}"${title}${active ? ` aria-sort="${direction}"` : ""}>
        <button class="heading-button" type="button" data-sort="${key}" aria-label="Sort by ${metrics[key].label}">
          ${metrics[key].label}${active ? `<span class="sort-marker" aria-hidden="true">${state.ascending ? "▴" : "▾"}</span>` : ""}
        </button>
      </th>`;
    }).join("")}
  </tr>`;
  if (focusColumn) find("ranking-head").querySelector(`[data-sort="${focusColumn}"]`)?.focus();

  if (visible.length === 0) {
    const totalColumns = metricColumns.length + (showFamily ? 3 : 2);
    find("ranking-body").innerHTML = `<tr><td class="empty" colspan="${totalColumns}">No matching methods. <button id="clear-filters" class="button button-outline" type="button">Clear filters</button></td></tr>`;
  } else {
    find("ranking-body").innerHTML = visible.map(method => {
      const position = rank.get(method.id);
      return `<tr class="${method.kind === "conventional" ? "baseline-row" : ""} ${position === 1 ? "leader" : ""}">
        <td class="rank-col">${position}</td>
        <td class="method-col">${methodButton(method)}</td>
        ${showFamily ? `<td class="paradigm-col">${escapeHtml(method.id === "tcs" ? "Substitution–relaxation" : method.family)}</td>` : ""}
        ${metricColumns.map(key => renderMetricCell(method, key, selected)).join("")}
      </tr>`;
    }).join("");
  }
  find("results-count").textContent = `${visible.length} of ${methods.length} methods`;
}

function renderMetricCell(method, key, selected) {
  const metric = metrics[key];
  const [minimum, maximum] = metricRanges[key];
  const relative = maximum === minimum ? 0.5 : (method[key] - minimum) / (maximum - minimum);
  const scale = metric.lower ? 1 - relative : relative;
  const colorIndex = Math.round(scale * (metricColors.length - 1));
  return `<td class="metric-col${key === selected ? " metric-active" : ""}" style="--metric-color:${metricColors[colorIndex]}">${metric.format(method[key])}</td>`;
}

function initFilters() {
  const familyFilter = find("family-filter");
  const families = [...new Set(methods.map(method => method.family))].sort();
  for (const family of families) familyFilter.add(new Option(family, family));
  familyFilter.addEventListener("change", renderLeaderboard);
  find("model-search").addEventListener("input", renderLeaderboard);
  find("ranking-head").addEventListener("click", event => {
    const key = event.target.closest("[data-sort]")?.dataset.sort;
    if (!key) return;
    state.ascending = key === state.metric ? !state.ascending : Boolean(metrics[key].lower);
    state.metric = key;
    renderLeaderboard();
  });
  find("ranking-body").addEventListener("click", event => {
    if (event.target.closest("#clear-filters")) {
      familyFilter.value = "";
      find("model-search").value = "";
      renderLeaderboard();
      find("model-search").focus();
    }
  });
}

const comparisonViews = {
  ...views,
  YESID: { label: "Overall", columns: ["YESID", "Y", "N", "P", "D", "P_syn", "t_gen_h", "t_eval_h", "t_h"] },
  E: { label: "Discovery rates", columns: ["E", "YE", "YIE", "P_syn_per_hour", "YESID", "t_gen_h", "t_eval_h", "t_h"] },
  timing: {
    label: "Stage timing",
    columns: ["t_gen_h", "relaxation_seconds", "hull_seconds", "phonon_seconds", "n1_seconds",
      "n2_seconds", "diversity_seconds", "synthesis_seconds", "other_evaluation_seconds", "t_h"],
  },
};

function initComparison() {
  const alphabetic = [...methods].sort((a, b) => a.name.localeCompare(b.name));
  for (const slot of ["a", "b"]) {
    const select = find(`compare-${slot}`);
    for (const method of alphabetic) select.add(new Option(method.name, method.id));
    select.value = slot === "a" ? methods[0].id : methods[1].id;
    select.addEventListener("change", () => renderComparison(slot));
  }
  for (const [key, view] of Object.entries(comparisonViews)) {
    find("compare-metric").add(new Option(view.label, key));
  }
  find("compare-metric").addEventListener("change", () => renderComparison());
  find("plot-mode").addEventListener("change", renderPlot);
  renderComparison();
}

function selectedMethods() {
  return ["a", "b"].map(slot => methodById.get(find(`compare-${slot}`).value));
}

function renderComparison(changedSlot = "a") {
  const [first, second] = selectedMethods();
  if (first.id === second.id) {
    const otherSlot = changedSlot === "a" ? "b" : "a";
    find(`compare-${otherSlot}`).value = methods.find(method => method.id !== first.id).id;
  }
  const [a, b] = selectedMethods();
  const columns = comparisonViews[find("compare-metric").value].columns;
  find("comparison-values").innerHTML = `<table class="compare-table">
    <caption class="sr-only">Head-to-head comparison of ${escapeHtml(a.name)} and ${escapeHtml(b.name)}</caption>
    <tbody>${columns.map(key => {
      const metric = metrics[key];
      const label = key === "YESID" ? "YESID (weighted classes/h)" : metric.detail || metric.label;
      const difference = (a[key] - b[key]) * (metric.lower ? -1 : 1);
      const aClass = difference > 0 ? "best" : "";
      const bClass = difference < 0 ? "best" : "";
      return `<tr><th scope="row">${label}</th><td class="${aClass}">${metric.format(a[key])}</td><td class="${bClass}">${metric.format(b[key])}</td></tr>`;
    }).join("")}</tbody>
  </table>`;
  renderPlot();
}

const plotModes = {
  discovery: {
    x: method => 100 * method.Y,
    y: method => method.P,
    xLabel: "Material yield (%)",
    yLabel: "Distinct new prototypes",
    xTicks: [0, 10, 20, 30, 40],
    yTicks: [0, 500, 1000, 1500, 2000],
    xMax: 40,
    yMax: 2000,
    detail: method => `${percent.format(method.Y)} yield · ${count.format(method.P)} distinct new prototypes`,
  },
  time: {
    x: method => method.t_h,
    y: method => method.YESID,
    xLabel: "Total active time (h)",
    yLabel: "YESID (weighted classes/h)",
    xTicks: [0, 1, 2, 3, 4, 5, 6],
    yTicks: [0, 5, 10, 15, 20, 25],
    xMax: 6,
    yMax: 26,
    detail: method => `${method.t_h.toFixed(2)} h active time · ${method.YESID.toFixed(2)} weighted classes/h`,
  },
  synthesis: {
    x: method => 100 * method.n1_synthesis_fraction,
    y: method => 100 * method.n2_synthesis_fraction,
    xLabel: "N₁ predicted synthesis pass (%)",
    yLabel: "N₂ predicted synthesis pass (%)",
    xTicks: [0, 10, 20, 30, 40, 50],
    yTicks: [0, 10, 20, 30, 40, 50],
    xMax: 50,
    yMax: 50,
    equalLine: true,
    detail: method => `N₁ ${method.n1_synthesis_passed}/${method.n1} (${percent.format(method.n1_synthesis_fraction)}) · N₂ ${method.n2_synthesis_passed}/${method.n2} (${percent.format(method.n2_synthesis_fraction)})`,
  },
};

function renderPlot() {
  const options = plotModes[find("plot-mode").value];
  const selected = new Set(selectedMethods().map(method => method.id));
  const left = 66;
  const right = 583;
  const top = 19;
  const bottom = 235;
  const x = value => left + value / options.xMax * (right - left);
  const y = value => bottom - value / options.yMax * (bottom - top);
  const grid = options.yTicks.map(tick => `<line class="chart-grid" x1="${left}" y1="${y(tick)}" x2="${right}" y2="${y(tick)}"></line>
    <text class="chart-tick" x="${left - 8}" y="${y(tick) + 5}" text-anchor="end">${count.format(tick)}</text>`).join("");
  const ticks = options.xTicks.map(tick => `<line class="chart-frame" x1="${x(tick)}" y1="${bottom}" x2="${x(tick)}" y2="${bottom - 5}"></line>
    <text class="chart-tick" x="${x(tick)}" y="${bottom + 20}" text-anchor="middle">${tick}</text>`).join("");
  const points = [...methods].sort((a, b) => Number(selected.has(a.id)) - Number(selected.has(b.id))).map(method => {
    const highlighted = selected.has(method.id);
    const label = `${method.name}, ${options.detail(method)}`;
    return `<circle class="chart-point ${highlighted ? "highlighted" : ""} ${method.id === "tcs" ? "tcs" : ""}"
      r="${highlighted ? 6.1 : 5.1}" cx="${x(options.x(method))}" cy="${y(options.y(method))}"
      tabindex="0" role="button" aria-label="${escapeHtml(label)}" data-point="${method.id}">
      <title>${escapeHtml(label)}</title></circle>`;
  }).join("");
  const labels = plotLabels(methods.filter(method => selected.has(method.id) || method.id === "tcs"), options, x, y, left, right, top, bottom);
  find("tradeoff-plot").innerHTML = `<svg viewBox="0 0 600 288" aria-label="${options.xLabel} and ${options.yLabel}">
    <g aria-hidden="true">
      ${grid}${ticks}
      ${options.equalLine ? `<line class="chart-guide" x1="${left}" y1="${bottom}" x2="${right}" y2="${top}"></line>` : ""}
      <rect class="chart-frame" x="${left}" y="${top}" width="${right - left}" height="${bottom - top}"></rect>
      <text class="chart-axis" x="${(left + right) / 2}" y="280" text-anchor="middle">${options.xLabel}</text>
      <text class="chart-axis" transform="translate(17 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">${options.yLabel}</text>
    </g>
    ${points}
    <g aria-hidden="true">${labels}</g>
  </svg>`;
  find("plot-details").textContent = "";

  for (const point of find("tradeoff-plot").querySelectorAll("[data-point]")) {
    const method = methodById.get(point.dataset.point);
    const updateDetails = () => {
      find("plot-details").textContent = `${method.name} · ${options.detail(method)}`;
    };
    point.addEventListener("pointerenter", updateDetails);
    point.addEventListener("focus", updateDetails);
    point.addEventListener("click", () => showMethod(method.id));
    point.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        showMethod(method.id);
      }
    });
  }
}

function plotLabels(plotted, options, x, y, left, right, top, bottom) {
  const occupied = [];
  return plotted.map(method => {
    const px = x(options.x(method));
    const py = y(options.y(method));
    const width = method.name.length * 7.55;
    const gap = options.radius ? options.radius(method) + 4 : 9;
    const clearance = options.radius ? 7 : 0;
    const choices = [[px + gap, py - 10], [px - width - gap, py - 10], [px + gap, py + 17], [px - width - gap, py + 17]];
    if (options.radius) choices.push([px - width / 2, py - gap], [px - width / 2, py + gap + 12]);
    const placement = choices.find(([lx, ly]) => lx >= left + 2 && lx + width <= right - 2 &&
      ly >= top + 13 && ly <= bottom - 4 &&
      !occupied.some(box => lx < box.x + box.width + clearance && box.x < lx + width + clearance && Math.abs(ly - box.y) < 17));
    if (!placement) return "";
    const [lx, ly] = placement;
    occupied.push({ x: lx, y: ly, width });
    return `<text class="chart-label" x="${lx}" y="${ly}">${escapeHtml(method.name)}</text>`;
  }).join("");
}

function showMethod(id) {
  const method = methodById.get(id);
  state.inspected = method.id;
  find("dialog-title").textContent = method.name;
  find("dialog-family").textContent = method.kind === "conventional" ? "Conventional substitution–relaxation" : method.family;
  const inventory = [
    ["Raw requests", method.M],
    ["Thermodynamic pass", method.T],
    ["Joint physical pass", method.TD],
    ["Qualified new materials", method.N],
    ["Weak novelty N₁", method.n1],
    ["Strong novelty N₂", method.n2],
    ["New prototypes", method.P],
    ["Synthesis-supported prototypes", method.P_syn],
  ];
  const derived = [
    ["Yield", metrics.Y.format(method.Y)],
    ["Efficiency", metrics.E.format(method.E) + " requests/h"],
    ["Synthesizability", metrics.S.format(method.S)],
    ["Innovation", metrics.I.format(method.I)],
    ["Diversity", metrics.D.format(method.D)],
    ["N₁ predicted synthesis pass", percent.format(method.n1_synthesis_fraction)],
    ["N₂ predicted synthesis pass", percent.format(method.n2_synthesis_fraction)],
    ["Material discovery rate", `${rate.format(method.YE)} materials/h`],
    ["Novel-prototype discovery rate", `${rate.format(method.YIE)} classes/h`],
    ["Supported prototype rate", rate.format(method.P_syn_per_hour) + " classes/h"],
    ["YESID", `${method.YESID.toFixed(2)} weighted classes/h`],
    ["Generation", `${method.t_gen_h.toFixed(3)} h`],
    ["Evaluation", `${method.t_eval_h.toFixed(2)} h`],
    ["Total active time", `${method.t_h.toFixed(2)} h`],
  ];
  find("dialog-content").innerHTML = `
    <dl class="detail-summary">${inventory.map(([label, number]) => `<div><dt>${label}</dt><dd>${count.format(number)}</dd></div>`).join("")}</dl>
    <dl class="detail-rates">${derived.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
  find("method-dialog").showModal();
}

function initDialog() {
  const dialog = find("method-dialog");
  dialog.addEventListener("click", event => {
    if (event.target === dialog) {
      const bounds = dialog.getBoundingClientRect();
      const inside = event.clientX >= bounds.left && event.clientX <= bounds.right &&
        event.clientY >= bounds.top && event.clientY <= bounds.bottom;
      if (!inside) dialog.close();
      return;
    }
    const slot = event.target.closest("[data-compare-slot]")?.dataset.compareSlot;
    if (!slot) return;
    find(`compare-${slot}`).value = state.inspected;
    renderComparison(slot);
    dialog.close();
    window.location.hash = "compare";
    renderRoute();
    find(`compare-${slot}`).focus({ preventScroll: true });
  });
}

function renderRoute(scroll = true) {
  const target = find(window.location.hash.slice(1));
  const view = target?.closest("[data-view]") || find("overview");
  for (const section of document.querySelectorAll("[data-view]")) {
    section.hidden = section !== view;
  }
  for (const link of document.querySelectorAll(".site-header nav a")) {
    if (link.hash === `#${view.id}`) {
      link.setAttribute("aria-current", "page");
      document.title = `CrystalGenBench · ${link.textContent}`;
    } else {
      link.removeAttribute("aria-current");
    }
  }
  if (scroll) {
    const scrollTarget = target?.closest("[data-view]") === view ? target : view;
    scrollTarget.scrollIntoView();
  }
}

function renderModels() {
  const order = find("model-order").value;
  const listed = [...learnedMethods];
  if (order === "name") listed.sort((a, b) => a.name.localeCompare(b.name));
  if (order === "parameters") listed.sort((a, b) =>
    modelMetadata[b.id].parameters_million - modelMetadata[a.id].parameters_million || a.name.localeCompare(b.name));
  find("models-index").innerHTML = listed.map(method => {
    const model = modelMetadata[method.id];
    return `<article class="model-entry">
      <div class="model-heading">
        <h2>${methodButton(method)}</h2>
        <span class="model-score"><strong>${metrics.YESID.format(method.YESID)}</strong> YESID</span>
      </div>
      <p class="model-backbone">${escapeHtml(model.paradigm)} · ${escapeHtml(model.backbone)}</p>
      <dl class="model-fields">
        <div><dt>Parameters</dt><dd>${model.parameters_million.toFixed(2)} M</dd></div>
        <div><dt>Explicit symmetry</dt><dd>${model.explicit_symmetry ? "Yes" : "No"}</dd></div>
      </dl>
      <div class="model-links">
        <a href="${escapeHtml(model.paper)}" target="_blank" rel="noopener" aria-label="${escapeHtml(method.name)} paper">Paper</a>
        <a href="${escapeHtml(model.github)}" target="_blank" rel="noopener" aria-label="${escapeHtml(method.name)} GitHub">GitHub</a>
        ${model.implementation ? `<a href="${escapeHtml(model.implementation)}" target="_blank" rel="noopener" title="Upstream code used for the evaluated implementation">CrystaLLM-pi</a>` : ""}
      </div>
    </article>`;
  }).join("");
}

function initDatasets() {
  const splits = [
    ["Training", dataset.splits.train],
    ["Validation", dataset.splits.validation],
    ["Test", dataset.splits.test],
    ["Total", dataset.records],
  ];
  find("dataset-splits").innerHTML = splits.map(([label, size]) =>
    `<tr><th scope="row">${label}</th><td>${count.format(size)}</td></tr>`).join("");
  const cohorts = [
    ["Learned", learnedMethods],
    ["TCS", methods.filter(method => method.kind === "conventional")],
    ["Total", methods],
  ];
  find("dataset-cohorts").innerHTML = cohorts.map(([label, members]) => `<tr>
    <th scope="row">${label}</th>
    <td>${members.length}</td>
    <td>${count.format(members.reduce((total, method) => total + method.M, 0))}</td>
    <td>${count.format(members.reduce((total, method) => total + method.N, 0))}</td>
  </tr>`).join("");
}

renderMetricPicker();
renderOverview();
initFilters();
initComparison();
initDialog();
renderLeaderboard();
renderModels();
initDatasets();
find("model-order").addEventListener("change", renderModels);
find("main").addEventListener("click", event => {
  const id = event.target.closest("[data-method]")?.dataset.method;
  if (id) showMethod(id);
});
document.querySelector(".skip-link").addEventListener("click", event => {
  event.preventDefault();
  find("main").focus();
});
const contactMenu = document.querySelector(".contact-menu");
document.addEventListener("click", event => {
  if (!contactMenu.contains(event.target) || event.target.closest("a")) contactMenu.open = false;
});
document.addEventListener("focusin", event => {
  if (!contactMenu.contains(event.target)) contactMenu.open = false;
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && contactMenu.open) {
    contactMenu.open = false;
    contactMenu.querySelector("summary").focus();
  }
});
renderRoute(Boolean(window.location.hash));
window.addEventListener("hashchange", () => renderRoute());
