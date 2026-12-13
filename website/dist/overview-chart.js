"use strict";

(() => {
  const chart = find("frontier-chart");
  const detail = find("frontier-detail");
  const metricSelect = find("frontier-metric");
  const controls = [...document.querySelectorAll("[data-frontier-mode]")];
  const baseline = methodById.get("tcs");
  const day = 86_400_000;
  const dateFormat = new Intl.DateTimeFormat("en", { timeZone: "UTC", dateStyle: "medium" });
  const formatTick = new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format;
  const submissions = new Map(learnedMethods.map(method => [
    method.id, Date.parse(`${modelMetadata[method.id].first_submission}T00:00:00Z`),
  ]));
  const firstYear = Math.min(...[...submissions.values()].map(time => new Date(time).getUTCFullYear()));
  const lastYear = Math.max(...[...submissions.values()].map(time => new Date(time).getUTCFullYear()));
  const firstDate = Math.min(...submissions.values()) - 85 * day;
  const lastDate = Math.max(...submissions.values()) + 95 * day;
  const timeMax = 1 + Math.ceil(Math.max(...methods.map(method => method.t_h)));
  const yieldRange = metricRanges.Y;
  let mode = "time";
  let lastWidth = 0;

  const xModes = {
    time: {
      label: "Total active time (h)",
      field: method => method.t_h,
      domain: [0, timeMax],
      ticks: Array.from({ length: timeMax + 1 }, (_, value) => [value, value]),
      lineLabel: "Best at each time budget",
    },
    date: {
      label: "First arXiv submission",
      field: method => submissions.get(method.id),
      domain: [firstDate, lastDate],
      ticks: Array.from({ length: lastYear - firstYear + 1 }, (_, index) => {
        const year = firstYear + index;
        return [Date.UTC(year, 0, 1), year];
      }).filter(([tick]) => tick >= firstDate && tick <= lastDate),
      lineLabel: "Best by date",
    },
  };
  const yAxes = {
    YESID: { label: "YESID (weighted classes/h)", step: 5 },
    Y: { label: "Material yield, Y (%)", step: 0.1, tickScale: 100 },
    I: { label: "Innovation, I (%)", step: 0.2, tickScale: 100 },
    D: { label: "Diversity, D", step: 0.05 },
    S: { label: "Synthesizability, S (%)", step: 0.1, tickScale: 100 },
    E: { label: "Efficiency, E (req/h)", step: 2000, suffix: " req/h" },
  };

  function score(method, key) {
    return metrics[key].format(method[key]) + (yAxes[key].suffix ?? "");
  }

  function pointDetail(method) {
    const key = metricSelect.value;
    const model = modelMetadata[method.id];
    const xValue = mode === "time" ? `${metrics.t_h.format(method.t_h)} h` : dateFormat.format(submissions.get(method.id));
    const yieldDetail = key === "Y" ? "" : ` · ${percent.format(method.Y)} yield`;
    const parameters = model ? ` · ${model.parameters_million.toFixed(2)} M parameters` : "";
    return `${method.name} · ${xValue} · ${key} ${score(method, key)}${yieldDetail}${parameters}`;
  }

  function renderFrontier() {
    const width = chart.clientWidth;
    if (width === 0) return;
    lastWidth = width;
    const xAxis = xModes[mode];
    const key = metricSelect.value;
    const yAxis = yAxes[key];
    const metricValue = method => method[key];
    const tickCount = Math.ceil(metricRanges[key][1] / yAxis.step);
    const yMax = (tickCount + 0.2) * yAxis.step;
    const yTicks = Array.from({ length: tickCount + 1 }, (_, index) => {
      const tick = index * yAxis.step;
      return [tick, formatTick(tick * (yAxis.tickScale ?? 1))];
    });
    const plotted = mode === "time" ? methods : learnedMethods;
    const height = width < 475 ? 298 : 360;
    const left = Math.max(49, 24 + 7 * yTicks.at(-1)[1].length);
    const right = width - 18;
    const top = 16;
    const bottom = height - 46;
    const x = value => left + (value - xAxis.domain[0]) / (xAxis.domain[1] - xAxis.domain[0]) * (right - left);
    const y = value => bottom - value / yMax * (bottom - top);
    const paramRadius = value => Math.sqrt(value) * (width < 475 ? 1.25 : 1.68);
    const radius = method => method.kind === "learned" ? paramRadius(modelMetadata[method.id].parameters_million) : 4.8;
    const ranked = [...plotted].sort((a, b) => xAxis.field(a) - xAxis.field(b) || metricValue(b) - metricValue(a));
    const frontier = [];
    for (const method of ranked) {
      if (frontier.length === 0 || metricValue(method) > metricValue(frontier.at(-1))) frontier.push(method);
    }
    const bestMethod = frontier.at(-1);
    const trace = frontier.map((method, i) => i === 0
      ? `M${x(xAxis.field(method))} ${y(metricValue(method))}`
      : `H${x(xAxis.field(method))} V${y(metricValue(method))}`).join(" ") + ` H${right}`;
    const grid = yTicks.map(([tick, label]) => `<line class="frontier-grid" x1="${left}" x2="${right}" y1="${y(tick)}" y2="${y(tick)}"/>
      <text class="frontier-tick" x="${left - 7}" y="${y(tick) + 4}" text-anchor="end">${label}</text>`).join("");
    const ticks = xAxis.ticks.map(([value, label]) => `<line class="frontier-grid frontier-vertical" x1="${x(value)}" x2="${x(value)}" y1="${top}" y2="${bottom}"/>
      <text class="frontier-tick" x="${x(value)}" y="${bottom + 17}" text-anchor="middle">${label}</text>`).join("");
    const dots = [...plotted].sort((a, b) => radius(b) - radius(a)).map(method => {
      const ratio = (method.Y - yieldRange[0]) / (yieldRange[1] - yieldRange[0]);
      const fill = metricColors[Math.round(ratio * (metricColors.length - 1))];
      const label = escapeHtml(pointDetail(method));
      const conventional = method.kind === "conventional";
      return `<circle class="frontier-point${conventional ? " frontier-tcs" : ""}" cx="${x(xAxis.field(method))}" cy="${y(metricValue(method))}"
        r="${radius(method)}" fill="${conventional ? "white" : fill}" data-overview-point="${method.id}" tabindex="0" role="button" aria-label="${label}">
        <title>${label}</title></circle>`;
    }).join("");
    const labeled = width < 475 ? [...new Set([bestMethod, ...frontier.slice(0, 2)])] : plotted;
    const labels = plotLabels(labeled, { x: xAxis.field, y: metricValue, radius }, x, y, left, right, top, bottom);
    const reference = mode === "date" ? `<line class="frontier-reference" x1="${left}" y1="${y(metricValue(baseline))}"
      x2="${right}" y2="${y(metricValue(baseline))}"/><text class="frontier-reference-label" x="${left + 4}"
      y="${y(metricValue(baseline)) - 5}">TCS ${score(baseline, key)}</text>` : "";
    chart.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="group" aria-label="${yAxis.label} versus ${xAxis.label}">
      <g aria-hidden="true">
        ${grid}${ticks}
        <path class="frontier-axes" d="M${left} ${top}V${bottom}H${right}"/>
        <path class="frontier-path" d="${trace}"/>
        ${reference}
        <text class="frontier-axis" x="${(left + right) / 2}" y="${height - 6}" text-anchor="middle">${xAxis.label}</text>
        <text class="frontier-axis" transform="translate(13,${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">${yAxis.label}</text>
      </g>
      ${dots}<g class="frontier-labels" aria-hidden="true">${labels}</g>
    </svg>`;
    find("frontier-line-label").textContent = xAxis.lineLabel;
    find("frontier-size-key").innerHTML = `<span>Parameters (M)</span><svg viewBox="0 0 100 43" width="100" height="43" aria-hidden="true">
      ${[5, 25, 80].map((value, index) => `<circle cx="${15 + index * 34}" cy="${31 - paramRadius(value)}" r="${paramRadius(value)}"/>
        <text x="${15 + index * 34}" y="42" text-anchor="middle">${value}</text>`).join("")}
    </svg>`;
    detail.textContent = pointDetail(bestMethod);
  }

  const colorBar = find("frontier-yield-scale");
  colorBar.style.background = `linear-gradient(to right, ${metricColors.join(",")})`;
  find("frontier-yield-ticks").innerHTML = [yieldRange[0], yieldRange[1]]
    .map(value => `<span>${(100 * value).toFixed(1)}</span>`).join("");
  const showPoint = event => {
    const point = event.target.closest("[data-overview-point]");
    if (point) detail.textContent = pointDetail(methodById.get(point.dataset.overviewPoint));
  };
  chart.addEventListener("pointerover", showPoint);
  chart.addEventListener("focusin", showPoint);
  chart.addEventListener("click", showPoint);
  chart.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      showPoint(event);
    }
  });
  for (const control of controls) {
    control.addEventListener("click", () => {
      mode = control.dataset.frontierMode;
      for (const button of controls) button.setAttribute("aria-pressed", String(button === control));
      renderFrontier();
    });
  }
  metricSelect.addEventListener("change", renderFrontier);
  new ResizeObserver(() => {
    if (chart.clientWidth !== lastWidth) renderFrontier();
  }).observe(chart);
  renderFrontier();
})();
