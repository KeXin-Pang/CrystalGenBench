"use strict";

(() => {
  const { distributions, element_symbols: elementSymbols, sizes } = window.CRYSTORIA_DISTRIBUTIONS;
  const splitSelect = document.getElementById("dataset-split");
  const count = new Intl.NumberFormat("en");
  const share = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 });
  const compact = new Intl.NumberFormat("en", { notation: "compact" });
  const periodicRows = [
    [1, 1, 1, 1], [2, 2, 1, 18],
    [3, 4, 2, 1], [5, 10, 2, 13],
    [11, 12, 3, 1], [13, 18, 3, 13],
    [19, 36, 4, 1], [37, 54, 5, 1],
    [55, 57, 6, 1], [72, 86, 6, 4],
    [87, 89, 7, 1], [104, 118, 7, 4],
    [58, 71, 9, 4], [90, 103, 10, 4],
  ];
  const crystalSystems = [
    ["Triclinic", 1, 2], ["Monoclinic", 3, 15], ["Orthorhombic", 16, 74],
    ["Tetragonal", 75, 142], ["Trigonal", 143, 167], ["Hexagonal", 168, 194], ["Cubic", 195, 230],
  ];
  const coverageColors = [
    [255, 255, 217], [237, 248, 177], [199, 233, 180], [127, 205, 187], [65, 182, 196],
    [29, 145, 192], [34, 94, 168], [37, 52, 148], [8, 29, 88],
  ];
  const coverageMaximum = Math.max(...[...distributions.all.elements, ...distributions.all.space_groups]
    .map(row => row.structures));
  const coverageLogMax = Math.max(1, Math.ceil(Math.log10(coverageMaximum)));
  const sequence = (first, last) => Array.from({ length: last - first + 1 }, (_, index) => first + index);
  const scales = {
    atoms: { x: "Atoms per primitive cell", ticks: [1, 8, 16, 24, 32, 40, 48] },
    components: { x: "Number of elements" },
    hull: { x: "Energy above hull (meV/atom)", unit: "meV/atom", ticks: [0, 25, 50, 75, 100] },
    frequency: { x: "Minimum phonon frequency (THz)", unit: "THz", ticks: [-0.1, 0.3, 0.7, 1.1, 1.5] },
  };

  function coverageStyle(total) {
    if (total === 0) return "";
    const position = Math.log10(total) / coverageLogMax * (coverageColors.length - 1);
    const first = coverageColors[Math.floor(position)];
    const last = coverageColors[Math.ceil(position)];
    const weight = position % 1;
    const rgb = first.map((channel, index) => Math.round(channel + weight * (last[index] - channel)));
    const [red, green, blue] = rgb.map(channel => {
      const value = channel / 255;
      return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
    });
    const luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
    return `--tile-fill:rgb(${rgb.join(" ")});--tile-ink:${luminance >= 0.179 ? "#000" : "#fff"};`;
  }

  function coverageTile(label, description, total, cohort, category, style = "") {
    const fraction = total / cohort;
    const prevalence = fraction > 0 && fraction < 0.0001 ? "&lt;0.01%" : share.format(fraction);
    const detail = `${description} · ${count.format(total)} structures (${prevalence})`;
    return `<button type="button" class="coverage-tile" tabindex="-1" data-category="${category}" data-count="${total}"
      aria-label="${detail}" style="${style}${coverageStyle(total)}">${label}</button>`;
  }

  function renderCoverage() {
    const split = splitSelect.value;
    const { elements, space_groups: spaceGroups } = distributions[split];
    const cohort = sizes[split];
    const elementCounts = new Map(elements.map(row => [row.category, row.structures]));
    const spaceGroupCounts = new Map(spaceGroups.map(row => [row.category, row.structures]));
    document.getElementById("dataset-scope").textContent = `Crystoria benchmark · ${count.format(cohort)} structures`;
    document.getElementById("element-coverage").textContent = `${elements.filter(row => row.structures > 0).length} elements`;
    document.getElementById("space-group-coverage").textContent = `${spaceGroups.filter(row => row.structures > 0).length} / 230`;
    const periodicTable = document.getElementById("periodic-table");
    periodicTable.innerHTML = periodicRows.map(([first, last, row, column]) =>
      sequence(first, last).map((z, index) => {
        const symbol = elementSymbols[z - 1];
        return coverageTile(symbol, `${symbol} (Z = ${z})`, elementCounts.get(z) ?? 0, cohort, z,
          `grid-row:${row};grid-column:${column + index};`);
      }).join("")
    ).join("");
    const spaceGroupMap = document.getElementById("space-group-map");
    spaceGroupMap.innerHTML = crystalSystems.map(([system, first, last]) =>
      `<div class="space-group-row"><span>${system}</span><div class="space-group-tiles">
        ${sequence(first, last).map(group =>
          coverageTile(group, `Space group ${group} · ${system}`, spaceGroupCounts.get(group), cohort, group)
        ).join("")}
      </div></div>`
    ).join("");

    for (const [map, entries, detailId] of [
      [periodicTable, elements, "element-detail"], [spaceGroupMap, spaceGroups, "space-group-detail"],
    ]) {
      const largest = entries.reduce((a, b) => a.structures >= b.structures ? a : b);
      const tile = map.querySelector(`[data-category="${largest.category}"]`);
      tile.tabIndex = 0;
      document.getElementById(detailId).textContent = tile.getAttribute("aria-label");
    }
  }

  function initCoverageReadout(mapId, detailId) {
    const map = document.getElementById(mapId);
    const detail = document.getElementById(detailId);
    const show = event => {
      const tile = event.target.closest(".coverage-tile");
      if (tile) detail.textContent = tile.getAttribute("aria-label");
    };
    map.addEventListener("pointerover", show);
    map.addEventListener("click", show);
    map.addEventListener("focusin", event => {
      const previous = map.querySelector('[tabindex="0"]');
      if (previous) previous.tabIndex = -1;
      event.target.tabIndex = 0;
      show(event);
    });
    map.addEventListener("keydown", event => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      const tiles = [...map.querySelectorAll(".coverage-tile")];
      const current = tiles.indexOf(event.target);
      const index = { ArrowLeft: current - 1, ArrowRight: current + 1, Home: 0, End: tiles.length - 1 }[event.key];
      event.preventDefault();
      tiles[Math.max(0, Math.min(tiles.length - 1, index))].focus();
    });
  }

  function formatTick(value) {
    return String(value).replace("-", "−");
  }

  function draw(element, split, metric, width) {
    const rows = distributions[split][metric];
    const scale = scales[metric];
    const histogram = Boolean(scale.unit);
    const maximum = 100 * Math.max(...Object.values(distributions).flatMap(group =>
      group[metric].map(row => row.share)));
    const step = [0.25, 0.5, 1, 2, 5, 10, 20, 25, 50].find(candidate => 4 * candidate >= maximum);
    const tickCount = Math.ceil(maximum / step);

    const left = 32;
    const right = width - 18;
    const top = 23;
    const bottom = 168;
    const band = (right - left) / rows.length;
    const barWidth = histogram ? band - 0.6 : band * 0.71;
    const y = value => bottom - value / (tickCount * step) * (bottom - top);
    const yTicks = Array.from({ length: tickCount + 1 }, (_, index) => {
      const value = index * step;
      return `<line class="distribution-grid" x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}"/>
        <text class="distribution-tick" x="${left - 5}" y="${y(value) + 4}" text-anchor="end">${value}</text>`;
    }).join("");
    const bars = rows.map((row, index) => {
      const category = histogram
        ? `${formatTick(row.lower)} to ${formatTick(row.upper)} ${scale.unit}`
        : row.label;
      const detail = `${category} · ${count.format(row.structures)} structures (${share.format(row.share)})`;
      const x = left + index * band + (band - barWidth) / 2;
      const head = y(row.share * 100);
      return `<rect class="distribution-bar" x="${x}" y="${head}" width="${barWidth}" height="${bottom - head}">
        <title>${detail}</title></rect>`;
    }).join("");

    const first = rows[0].lower;
    const last = rows.at(-1).upper;
    const xTicks = (histogram ? scale.ticks : rows.map(row => row.category))
      .filter(category => histogram || !scale.ticks || scale.ticks.includes(category))
      .map(category => {
        const index = rows.findIndex(row => row.category === category);
        const position = histogram
          ? left + (category - first) / (last - first) * (right - left)
          : left + (index + 0.5) * band;
        const label = histogram ? formatTick(category) : rows[index].label;
        return `<line class="distribution-frame" x1="${position}" x2="${position}" y1="${bottom}" y2="${bottom - 4}"/>
          <text class="distribution-tick" x="${position}" y="${bottom + 16}" text-anchor="middle">${label}</text>`;
      }).join("");
    const splitName = splitSelect.selectedOptions[0].textContent;

    element.innerHTML = `<svg viewBox="0 0 ${width} 209" role="img"
      aria-label="${scale.x}, ${splitName}, ${count.format(sizes[split])} structures">
      <text class="distribution-axis" x="${left}" y="13">Structures (%)</text>
      ${yTicks}
      ${bars}
      <rect class="distribution-frame" x="${left}" y="${top}" width="${right - left}" height="${bottom - top}"/>
      ${xTicks}
      <text class="distribution-axis" x="${(left + right) / 2}" y="205" text-anchor="middle">${scale.x}</text>
    </svg>`;
  }

  const gradient = coverageColors.map(rgb => `rgb(${rgb.join(" ")})`).join(",");
  document.getElementById("coverage-legend").innerHTML = `
    <div class="coverage-log-scale">
      <span>Structures (log scale)</span>
      <div class="coverage-gradient" style="background:linear-gradient(to right,${gradient})"></div>
      <div class="coverage-ticks">${sequence(0, coverageLogMax).map(i => `<span>${compact.format(10 ** i)}</span>`).join("")}</div>
    </div>
    <span class="coverage-zero"><i aria-hidden="true"></i>0</span>`;
  renderCoverage();
  splitSelect.addEventListener("change", renderCoverage);
  initCoverageReadout("periodic-table", "element-detail");
  initCoverageReadout("space-group-map", "space-group-detail");

  for (const chart of ["complexity", "stability"]) {
    const element = document.getElementById(`${chart}-distribution`);
    const metricSelect = document.getElementById(`dataset-${chart}`);
    const redraw = () => {
      if (!element.clientWidth) return;
      draw(element, splitSelect.value, metricSelect.value, element.clientWidth);
    };
    new ResizeObserver(redraw).observe(element);
    splitSelect.addEventListener("change", redraw);
    metricSelect.addEventListener("change", redraw);
  }
})();
