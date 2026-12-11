"use strict";

(() => {
  const chart = find("frontier-chart");
  const detail = find("frontier-detail");
  const controls = [...document.querySelectorAll("[data-frontier-mode]")];
  const baseline = methodById.get("tcs");
  const bestMethod = methods[0];
  const day = 86_400_000;
  const dateFormat = new Intl.DateTimeFormat("en", { timeZone: "UTC", dateStyle: "medium" });
  const submissions = new Map(learnedMethods.map(method => [
    method.id, Date.parse(`${modelMetadata[method.id].first_submission}T00:00:00Z`),
  ]));
  const firstYear = Math.min(...[...submissions.values()].map(time => new Date(time).getUTCFullYear()));
  const lastYear = Math.max(...[...submissions.values()].map(time => new Date(time).getUTCFullYear()));
  const firstDate = Math.min(...submissions.values()) - 85 * day;
  const lastDate = Math.max(...submissions.values()) + 95 * day;
  const timeMax = 1 + Math.ceil(Math.max(...methods.map(method => method.t_h)));
  const yieldRange = metricRanges.Y;
  const yMax = 1 + Math.ceil(metricRanges.YIDSE[1] / 5) * 5;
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

  function pointDetail(method) {
    const model = modelMetadata[method.id];
    const xValue = mode === "time" ? `${metrics.t_h.format(method.t_h)} h` : dateFormat.format(submissions.get(method.id));
    const parameters = model ? ` · ${model.parameters_million.toFixed(2)} M parameters` : "";
    return `${method.name} · ${xValue} · YIDSE ${metrics.YIDSE.format(method.YIDSE)} · ${percent.format(method.Y)} yield${parameters}`;
  }

  function renderFrontier() {
    const width = chart.clientWidth;
    if (width === 0) return;
    lastWidth = width;
    const axis = xModes[mode];
    const plotted = mode === "time" ? methods : learnedMethods;
    const height = width < 475 ? 298 : 360;
    const left = 49;
    const right = width - 18;
    const top = 16;
    const bottom = height - 46;
    const x = value => left + (value - axis.domain[0]) / (axis.domain[1] - axis.domain[0]) * (right - left);
    const y = value => bottom - value / yMax * (bottom - top);
    const paramRadius = value => Math.sqrt(value) * (width < 475 ? 1.25 : 1.68);
    const radius = method => method.kind === "learned" ? paramRadius(modelMetadata[method.id].parameters_million) : 4.8;
    const ranked = [...plotted].sort((a, b) => axis.field(a) - axis.field(b) || b.YIDSE - a.YIDSE);
    const frontier = [];
    for (const method of ranked) {
      if (frontier.length === 0 || method.YIDSE > frontier.at(-1).YIDSE) frontier.push(method);
    }
    const trace = frontier.map((method, i) => i === 0
      ? `M${x(axis.field(method))} ${y(method.YIDSE)}`
      : `H${x(axis.field(method))} V${y(method.YIDSE)}`).join(" ") + ` H${right}`;
    const grid = Array.from({ length: Math.floor(yMax / 5) + 1 }, (_, index) => {
      const value = index * 5;
      return `<line class="frontier-grid" x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}"/>
        <text class="frontier-tick" x="${left - 7}" y="${y(value) + 4}" text-anchor="end">${value}</text>`;
    }).join("");
    const ticks = axis.ticks.map(([value, label]) => `<line class="frontier-grid frontier-vertical" x1="${x(value)}" x2="${x(value)}" y1="${top}" y2="${bottom}"/>
      <text class="frontier-tick" x="${x(value)}" y="${bottom + 17}" text-anchor="middle">${label}</text>`).join("");
    const dots = [...plotted].sort((a, b) => radius(b) - radius(a)).map(method => {
      const ratio = (method.Y - yieldRange[0]) / (yieldRange[1] - yieldRange[0]);
      const fill = metricColors[Math.round(ratio * (metricColors.length - 1))];
      const label = escapeHtml(pointDetail(method));
      const conventional = method.kind === "conventional";
      return `<circle class="frontier-point${conventional ? " frontier-tcs" : ""}" cx="${x(axis.field(method))}" cy="${y(method.YIDSE)}"
        r="${radius(method)}" fill="${conventional ? "white" : fill}" data-overview-point="${method.id}" tabindex="0" role="button" aria-label="${label}">
        <title>${label}</title></circle>`;
    }).join("");
    const labeled = width < 475 ? [...new Set([bestMethod, ...frontier.slice(0, 2)])] : plotted;
    const labels = plotLabels(labeled, { x: axis.field, y: method => method.YIDSE, radius }, x, y, left, right, top, bottom);
    const reference = mode === "date" ? `<line class="frontier-reference" x1="${left}" y1="${y(baseline.YIDSE)}"
      x2="${right}" y2="${y(baseline.YIDSE)}"/><text class="frontier-reference-label" x="${left + 4}"
      y="${y(baseline.YIDSE) - 5}">TCS ${baseline.YIDSE.toFixed(2)}</text>` : "";
    chart.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="group" aria-label="YIDSE versus ${axis.label}">
      <g aria-hidden="true">
        ${grid}${ticks}
        <path class="frontier-axes" d="M${left} ${top}V${bottom}H${right}"/>
        <path class="frontier-path" d="${trace}"/>
        ${reference}
        <text class="frontier-axis" x="${(left + right) / 2}" y="${height - 6}" text-anchor="middle">${axis.label}</text>
        <text class="frontier-axis" transform="translate(13,${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">YIDSE (weighted classes/h)</text>
      </g>
      ${dots}<g class="frontier-labels" aria-hidden="true">${labels}</g>
    </svg>`;
    find("frontier-line-label").textContent = axis.lineLabel;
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
  new ResizeObserver(() => {
    if (chart.clientWidth !== lastWidth) renderFrontier();
  }).observe(chart);
  renderFrontier();
})();
