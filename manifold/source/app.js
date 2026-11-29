import { AmbientLight, Deck, DirectionalLight, LightingEffect, OrthographicView, OrbitView } from '@deck.gl/core';
import { ScatterplotLayer, PathLayer, LineLayer, TextLayer } from '@deck.gl/layers';
import { TripsLayer } from '@deck.gl/geo-layers';
import { SimpleMeshLayer } from '@deck.gl/mesh-layers';
import { SphereGeometry } from '@luma.gl/engine';
import { tableFromIPC } from 'apache-arrow';

const SPHERE_SEGMENTS = { nlat: 16, nlong: 24 };
const MARKER_SPHERE = new SphereGeometry(SPHERE_SEGMENTS);
const SPHERE_POSITIONS = MARKER_SPHERE.attributes.POSITION.value;
const BAND_COLORS = Float32Array.from(SPHERE_POSITIONS, (_, i) =>
  Math.abs(SPHERE_POSITIONS[i - i % 3 + 2]) < 0.01 ? 0.38 : 1
);
const BANDED_SPHERE = new SphereGeometry({
  ...SPHERE_SEGMENTS,
  attributes: { COLOR_0: { size: 3, value: BAND_COLORS } },
});
const SPHERE_MATERIAL = { ambient: 0.52, diffuse: 0.82, shininess: 24, specularColor: [95, 95, 95] };

// Official BIT Showcase Mineral Expanded 10-color palette (Interface Design Guidelines v3)
const MINERAL_EXPANDED = [
  [72, 129, 177],  // 0: Slate blue   #4881B1
  [133, 120, 84],  // 1: Forge brass  #857854
  [44, 91, 76],    // 2: Deep teal    #2C5B4C
  [133, 82, 128],  // 3: Heather      #855280
  [106, 46, 17],   // 4: Burnt umber  #6A2E11
  [89, 97, 23],    // 5: Olive        #596117
  [179, 93, 107],  // 6: Oxide rose   #B35D6B
  [45, 131, 141],  // 7: Mineral cyan #2D838D
  [75, 78, 133],   // 8: Indigo       #4B4E85
  [181, 107, 53],  // 9: Copper       #B56B35
];

const MINERAL_HEX = [
  '#4881B1', '#857854', '#2C5B4C', '#855280', '#6A2E11',
  '#596117', '#B35D6B', '#2D838D', '#4B4E85', '#B56B35',
];

const FRIENDLY_DOMAINS = {
  energy_power_transition: 'Clean Power & Grid',
  ghg_emissions_carbon_budget: 'Greenhouse Gas Emissions',
  adaptation_resilience_climate_risk_impacts: 'Climate Risks & Heat',
  transport_mobility: 'Transport & EVs',
  climate_finance_carbon_markets_economics: 'Climate Finance & Pricing',
  physical_climate_atmosphere_oceans_cryosphere: 'Temperature & Rainfall',
  land_use_forests_agriculture_biodiversity: 'Forests & Land Use',
  buildings_cities_urban_infrastructure: 'Buildings & Cities',
  policy_commitments_governance_netzero: 'Climate Laws & Codes',
  industry_materials_circularity: 'Industry & Materials',
};

function friendlyDomain(d) {
  return FRIENDLY_DOMAINS[d] || String(d).replace(/_/g, ' ');
}

function rgbCss(rgb, a = 1) {
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;
}

// Discrete 5-band coverage classes using exact Mineral Expanded hues (per BIT guideline: discrete bands, no monochrome ramp)
function coverageBandColor(cov) {
  if (cov >= 0.18) return MINERAL_EXPANDED[2]; // Deep teal (>=18% measured)
  if (cov >= 0.12) return MINERAL_EXPANDED[0]; // Slate blue (12-18%)
  if (cov >= 0.07) return MINERAL_EXPANDED[7]; // Mineral cyan (7-12%)
  if (cov >= 0.03) return MINERAL_EXPANDED[1]; // Forge brass (3-7%)
  return [138, 141, 132];                      // Neutral unreported/sparse (<3%)
}

// --- Client-Side Linear Algebra & Parametric UMAP Forward Pass (<0.3 ms) ---
function solveLinear32(A_mat, b_vec) {
  const n = b_vec.length;
  const M = new Float64Array(n * (n + 1));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) M[i * (n + 1) + j] = A_mat[i][j];
    M[i * (n + 1) + n] = b_vec[i];
  }
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxAbs = Math.abs(M[col * (n + 1) + col]);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row * (n + 1) + col]);
      if (v > maxAbs) { maxAbs = v; pivot = row; }
    }
    if (pivot !== col) {
      for (let j = col; j <= n; j++) {
        const tmp = M[col * (n + 1) + j];
        M[col * (n + 1) + j] = M[pivot * (n + 1) + j];
        M[pivot * (n + 1) + j] = tmp;
      }
    }
    const diag = M[col * (n + 1) + col] || 1e-9;
    for (let row = col + 1; row < n; row++) {
      const factor = M[row * (n + 1) + col] / diag;
      for (let j = col; j <= n; j++) {
        M[row * (n + 1) + j] -= factor * M[col * (n + 1) + j];
      }
    }
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i * (n + 1) + n];
    for (let j = i + 1; j < n; j++) sum -= M[i * (n + 1) + j] * x[j];
    x[i] = sum / (M[i * (n + 1) + i] || 1e-9);
  }
  return x;
}

function matVec(W, x, b) {
  const rows = W.length;
  const cols = x.length;
  const out = new Float64Array(rows);
  for (let i = 0; i < rows; i++) {
    let s = b ? b[i] : 0;
    const wi = W[i];
    for (let j = 0; j < cols; j++) s += wi[j] * x[j];
    out[i] = s;
  }
  return out;
}

function layerNorm1D(x, w, b) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) { const d = x[i] - mean; v += d * d; }
  const inv = 1.0 / Math.sqrt(v / n + 1e-5);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = ((x[i] - mean) * inv) * w[i] + b[i];
  return out;
}

function siluInPlace(x) {
  for (let i = 0; i < x.length; i++) {
    const v = Math.max(-30, Math.min(30, x[i]));
    x[i] = x[i] / (1.0 + Math.exp(-v));
  }
  return x;
}

function forwardPumap(zVec, zStdScale, netWeights, lo, hi) {
  const D = zVec.length;
  let norm2 = 0;
  for (let i = 0; i < D; i++) norm2 += zVec[i] * zVec[i];
  const invNorm = 1.0 / Math.max(Math.sqrt(norm2), 1e-9);
  const zin = new Float64Array(D);
  for (let i = 0; i < D; i++) {
    zin[i] = 0.45 * (zVec[i] / zStdScale) + 0.55 * (zVec[i] * invNorm) * 2.2;
  }
  const skip = matVec(netWeights['linear_skip.weight'], zin, netWeights['linear_skip.bias']);
  let h = matVec(netWeights['mlp.0.weight'], zin, netWeights['mlp.0.bias']);
  h = layerNorm1D(h, netWeights['mlp.1.weight'], netWeights['mlp.1.bias']);
  siluInPlace(h);
  h = matVec(netWeights['mlp.3.weight'], h, netWeights['mlp.3.bias']);
  h = layerNorm1D(h, netWeights['mlp.4.weight'], netWeights['mlp.4.bias']);
  siluInPlace(h);
  const out = matVec(netWeights['mlp.6.weight'], h, netWeights['mlp.6.bias']);
  const dOut = skip.length;
  const scaled = new Array(dOut);
  for (let k = 0; k < dOut; k++) {
    const raw = skip[k] + out[k];
    scaled[k] = -100.0 + 200.0 * (raw - lo[k]) / Math.max(hi[k] - lo[k], 1e-6);
  }
  return scaled;
}

const STYLES_CSS = `
.bit-mf-root {
  --color-paper: #f3f2ee;
  --color-ink: #2b2e2c;
  --color-muted: #5d6059;
  --color-action: #282b29;
  --color-deep-soft: #3c403b;
  --color-action-hover: #4c514a;
  --color-line: #d4d4ca;
  --color-line-strong: #b6b6aa;
  --color-surface-soft: #e9e8e0;
  --color-surface-feature: #deded3;
  --color-accent: #857854;
  --color-link-hover: #74633b;
  --color-focus: #7b6a3f;
  --font-sans: Arial, Helvetica, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-family: var(--font-sans);
  color: var(--color-ink);
  background: var(--color-paper);
  display: grid;
  grid-template:
    "toolbar toolbar toolbar" auto
    "filters filters filters" auto
    "left map right" minmax(0, 1fr)
    "guide guide guide" auto
    / clamp(215px, 21vw, 290px) minmax(0, 1fr) clamp(250px, 25vw, 360px);
  min-width: 0;
  min-height: 0;
  border: 1px solid var(--color-line);
  border-radius: 8px;
  overflow: hidden;
}
.bit-mf-root *, .bit-mf-root *::before, .bit-mf-root *::after { box-sizing: border-box; }
.bit-mf-root [hidden] { display: none; }
.bit-mf-root button, .bit-mf-root select, .bit-mf-root input { font-family: inherit; }
.bit-mf-root :focus-visible { outline: none; box-shadow: 0 0 0 3px var(--color-focus); }

.mf-guide-bar {
  grid-area: guide;
  background: var(--color-surface-soft);
  border-top: 1px solid var(--color-line);
  padding: 8px 16px;
  font-size: 13px;
  line-height: 1.45;
}
.mf-guide-summary {
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.mf-guide-cards {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px;
  margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--color-line);
}
.mf-guide-card {
  background: var(--color-paper); border: 1px solid var(--color-line); border-radius: 8px; padding: 10px 12px;
}
.mf-guide-card h4 { margin: 0 0 4px; font-size: 14px; font-weight: 400; letter-spacing: -0.02em; color: var(--color-ink); }
.mf-guide-card p { margin: 0; font-size: 12.5px; color: var(--color-muted); line-height: 1.45; }
@media (min-width: 981px) {
  .mf-guide-cards { max-height: 20vh; overflow-y: auto; }
}

.mf-toolbar, .mf-filters {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px;
  padding: 10px 16px; background: var(--color-paper); border-bottom: 1px solid var(--color-line);
}
.mf-toolbar { grid-area: toolbar; }
.mf-filters { grid-area: filters; }
.mf-ctrl { display: inline-flex; align-items: center; gap: 6px; min-width: 0; max-width: 100%; font-size: 13px; color: var(--color-ink); }
.mf-ctrl select { min-width: 0; }
.mf-ctrl label { flex-shrink: 0; }
.mf-ctrl label { color: var(--color-muted); font-size: 12px; }
.mf-select, .mf-btn {
  background: var(--color-paper); color: var(--color-ink); border: 1px solid var(--color-line-strong);
  border-radius: 6px; padding: 6px 10px; font-size: 13px; cursor: pointer; line-height: 1.2;
}
.mf-btn:hover, .mf-select:hover { border-color: var(--color-ink); }
.mf-btn-primary {
  background: var(--color-action); color: var(--color-paper); border-color: var(--color-action);
}
.mf-btn-primary:hover { background: var(--color-action-hover); border-color: var(--color-action-hover); }
.mf-btn-subtle { background: var(--color-surface-soft); }
.mf-scrubber { display: flex; align-items: center; gap: 8px; flex: 1 1 220px; min-width: 200px; }
.mf-scrubber input[type="range"] { flex: 1; min-width: 0; accent-color: var(--color-action); cursor: pointer; }
.mf-year-pill {
  font-family: var(--font-mono); font-size: 14px; font-variant-numeric: tabular-nums;
  background: var(--color-surface-feature); padding: 3px 8px; border-radius: 999px; border: 1px solid var(--color-line-strong);
}
.mf-telemetry {
  font-family: var(--font-mono); font-size: 11.5px; color: var(--color-muted);
  background: var(--color-surface-soft); border: 1px solid var(--color-line);
  padding: 4px 10px; border-radius: 999px;
}

.mf-tip-btn {
  display: inline-flex; align-items: center; justify-content: center;
  width: 17px; height: 17px; border-radius: 999px;
  border: 1px solid var(--color-line-strong); background: var(--color-surface-soft);
  color: var(--color-muted); font-size: 11px; font-family: var(--font-mono);
  cursor: help; padding: 0; line-height: 1; flex-shrink: 0;
}
.mf-tip-btn:hover, .mf-tip-btn:focus { background: var(--color-action); color: var(--color-paper); border-color: var(--color-action); }

.mf-rail-left, .mf-rail-right {
  background: var(--color-paper); padding: 12px 14px; min-width: 0; min-height: 0; overflow-y: auto;
}
.mf-rail-left { grid-area: left; border-right: 1px solid var(--color-line); }
.mf-rail-right { grid-area: right; border-left: 1px solid var(--color-line); }
.mf-canvas-stage {
  grid-area: map; position: relative; min-height: 0; min-width: 0;
  background: #efeee8;
}
.mf-canvas-caption {
  position: absolute; left: 12px; bottom: 10px; max-width: calc(100% - 24px); z-index: 5; pointer-events: none;
  background: rgba(243, 242, 238, 0.92); border: 1px solid var(--color-line);
  border-radius: 6px; padding: 5px 9px; font-size: 11.5px; color: var(--color-muted);
}
@media (max-width: 980px) {
  .bit-mf-root {
    grid-template:
      "toolbar" auto
      "map" clamp(280px, 52vh, 520px)
      "filters" auto
      "guide" auto
      "left" auto
      "right" auto
      / minmax(0, 1fr);
  }
  .mf-toolbar, .mf-filters { padding: 8px 10px; gap: 8px 10px; }
  .mf-scrubber { min-width: 130px; }
  .mf-filters { border-top: 1px solid var(--color-line); }
  .mf-rail-left, .mf-rail-right { border: 0; border-top: 1px solid var(--color-line); }
}

.mf-sec-hdr {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  margin: 0 0 8px; font-size: 13px; font-weight: 400; letter-spacing: -0.01em; color: var(--color-ink);
  border-bottom: 1px solid var(--color-line); padding-bottom: 5px;
}
.mf-leg-row {
  display: flex; align-items: center; gap: 7px; padding: 4px 2px; font-size: 12px;
  border-bottom: 1px solid rgba(212, 212, 202, 0.45); cursor: pointer;
}
.mf-leg-row:hover { background: var(--color-surface-soft); }
.mf-swatch {
  width: 12px; height: 12px; border-radius: 50%; flex-shrink: 0; position: relative;
  border: 1px solid rgba(43, 46, 44, 0.25);
}
.mf-swatch.hollow::after {
  content: ""; position: absolute; inset: 3px; border-radius: 50%; background: var(--color-paper);
}
.mf-leg-code { font-family: var(--font-mono); font-size: 10.5px; color: var(--color-muted); min-width: 24px; }
.mf-leg-name { flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mf-pill {
  font-size: 10px; font-family: var(--font-mono); padding: 1px 6px; border-radius: 999px;
  border: 1px solid var(--color-line-strong); background: var(--color-surface-soft); color: var(--color-ink);
}
.mf-pill-grow { background: #dfeae4; border-color: #9ab9ac; color: #204539; }

.mf-whatif-panel {
  margin-top: 14px; padding: 11px 12px; background: var(--color-surface-soft);
  border: 1px solid var(--color-line-strong); border-radius: 8px;
}
.mf-whatif-note { font-size: 12px; color: var(--color-muted); line-height: 1.4; margin: 4px 0 8px; }
.mf-preset-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.mf-preset-btn {
  font-size: 11.5px; padding: 5px 8px; border-radius: 6px;
  background: var(--color-paper); border: 1px solid var(--color-line-strong); cursor: pointer;
}
.mf-preset-btn:hover { background: var(--color-surface-feature); border-color: var(--color-ink); }
.mf-whatif-live {
  margin-top: 9px; padding: 8px 10px; background: var(--color-paper);
  border: 1.5px solid var(--color-action); border-radius: 6px; font-size: 12px; line-height: 1.45;
}

.mf-kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin: 10px 0 14px; }
.mf-kpi {
  background: var(--color-surface-soft); border: 1px solid var(--color-line); border-radius: 6px; padding: 7px 8px;
}
.mf-kpi-top { display: flex; align-items: center; justify-content: space-between; gap: 4px; font-size: 11px; color: var(--color-muted); }
.mf-kpi-val { font-family: var(--font-mono); font-size: 13px; font-variant-numeric: tabular-nums; margin-top: 3px; color: var(--color-ink); }

.mf-driver-card {
  background: var(--color-surface-soft); border: 1px solid var(--color-line); border-radius: 6px;
  padding: 7px 9px; margin-bottom: 6px;
}
.mf-driver-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; font-size: 12.5px; }
.mf-driver-title { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--color-ink); }
.mf-driver-num { font-family: var(--font-mono); font-size: 11.5px; font-variant-numeric: tabular-nums; flex-shrink: 0; color: var(--color-ink); }
.mf-driver-sub {
  display: flex; justify-content: space-between; align-items: center; gap: 6px;
  font-size: 11px; color: var(--color-muted); margin: 3px 0 5px;
}
.mf-bar-track { height: 5px; background: var(--color-paper); border-radius: 3px; overflow: hidden; border: 1px solid var(--color-line); }
.mf-bar-fill { height: 100%; }

.mf-dom-row { display: flex; align-items: center; gap: 6px; margin-bottom: 5px; font-size: 11.5px; }
.mf-dom-lbl { width: 132px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--color-ink); }
.mf-dom-track { flex: 1; height: 6px; background: var(--color-surface-soft); border: 1px solid var(--color-line); border-radius: 3px; overflow: hidden; }
.mf-dom-val { width: 52px; text-align: right; font-family: var(--font-mono); font-size: 11px; font-variant-numeric: tabular-nums; }

.bit-mf-floating-tip {
  position: fixed; z-index: 99999; max-width: 310px; pointer-events: none;
  background: #282b29; color: #f3f2ee; border: 1px solid #4c514a;
  border-radius: 8px; padding: 9px 11px; font-family: Arial, Helvetica, sans-serif;
  font-size: 12.5px; line-height: 1.45; box-shadow: 0 8px 24px rgba(24, 27, 24, 0.22);
  display: none;
}
`;

function injectStylesOnce() {
  if (document.getElementById('bit-mf-styles')) return;
  const st = document.createElement('style');
  st.id = 'bit-mf-styles';
  st.textContent = STYLES_CSS;
  document.head.appendChild(st);
}

function getFloatingTip() {
  let el = document.getElementById('bit-mf-floating-tip');
  if (!el) {
    el = document.createElement('div');
    el.id = 'bit-mf-floating-tip';
    el.className = 'bit-mf-floating-tip';
    el.setAttribute('role', 'tooltip');
    document.body.appendChild(el);
  }
  return el;
}

export async function mountBITManifoldExplorer(container, opts = {}) {
  injectStylesOnce();
  const baseUrl = (opts.baseUrl || window.MANIFOLD_BASE_URL || '.').replace(/\/$/, '');
  const tipEl = getFloatingTip();

  container.innerHTML = `
    <div class="bit-mf-root">
      <div class="mf-toolbar">
        <button type="button" id="mf-play-btn" class="mf-btn mf-btn-primary">▶ Play 1970–2026</button>
        <div class="mf-scrubber">
          <label for="mf-year-slider">Year</label>
          <input id="mf-year-slider" type="range" min="1970" max="2026" step="0.2" value="2025" />
          <span id="mf-year-readout" class="mf-year-pill">2025</span>
        </div>

        <div class="mf-ctrl">
          <label for="mf-view-select">Map View</label>
          <select id="mf-view-select" class="mf-select">
            <option value="pumap2d">2D Country Map (Smooth Paths)</option>
            <option value="pumap3d">3D Interactive Map (Drag to Rotate)</option>
            <option value="aligned2d">2D Decade-Aligned Map</option>
            <option value="mfa3d">3D Main Summary Axes (Axes 1–3)</option>
          </select>
          <button type="button" class="mf-tip-btn" data-tip="Choose how the 897 indicators are flattened onto your screen. The 2D and 3D Smooth Maps use a neural network (Parametric UMAP) so country paths do not tear apart across years. In 3D views, drag to rotate and scroll to zoom.">?</button>
        </div>
      </div>

      <div class="mf-filters">
        <div class="mf-ctrl">
          <label for="mf-color-select">Color By</label>
          <select id="mf-color-select" class="mf-select">
            <option value="primary">Climate &amp; Energy Groups</option>
            <option value="coarse">8 Broad Global Groups</option>
            <option value="fine">Detailed Subgroups</option>
            <option value="hdbscan">Core Groups vs. In-Between Countries</option>
            <option value="coverage">Measured Data Completeness</option>
          </select>
          <button type="button" class="mf-tip-btn" data-tip="Groups are discovered automatically across all 57 years on the 64-dimension latent manifold (Leiden & HDBSCAN clustering), allowing newly emerging clean-energy groups to appear over time instead of freezing groups to a single year.">?</button>
        </div>

        <div class="mf-ctrl">
          <label for="mf-era-select">Era Tile</label>
          <select id="mf-era-select" class="mf-select">
            <option value="all" data-y0="1970" data-y1="2026">All Years (1970–2026)</option>
            <option value="2015_2026" data-y0="2015" data-y1="2026">Paris Era (2015–2026)</option>
            <option value="2005_2014" data-y0="2005" data-y1="2014">2005–2014</option>
            <option value="1990_2004" data-y0="1990" data-y1="2004">Kyoto Era (1990–2004)</option>
            <option value="1970_1989" data-y0="1970" data-y1="1989">Historical (1970–1989)</option>
          </select>
          <button type="button" class="mf-tip-btn" data-tip="Streams pre-partitioned static Apache Arrow (.arrow) era tiles directly into the browser without needing a backend database server, bounding playback to that historical window.">?</button>
        </div>

        <div class="mf-ctrl">
          <label for="mf-agg-select">Benchmarks</label>
          <select id="mf-agg-select" class="mf-select">
            <option value="regions" selected>Global + 5 UN Regions</option>
            <option value="clusters">Global + Cluster Centroids</option>
            <option value="none">Countries Only</option>
          </select>
          <button type="button" class="mf-tip-btn" data-tip="Overlays summary markers and 1970–2026 paths for the World (GLOBAL), the 5 UN World Regions, or the Climate & Energy Clusters. Click any ◆ benchmark marker on the map (or pick it in Selected Country / Scope) to inspect its top indicator drivers!">?</button>
        </div>

        <label class="mf-ctrl" style="cursor:pointer;">
          <input id="mf-chk-trails" type="checkbox" checked />
          <span>Paths</span>
        </label>
        <label class="mf-ctrl" style="cursor:pointer;">
          <input id="mf-chk-edges" type="checkbox" />
          <span>Similar Countries</span>
          <button type="button" class="mf-tip-btn" data-tip="Draws lines between countries that have the closest overall indicator profiles in the selected year (using fast HNSW cosine similarity).">?</button>
        </label>
        <label class="mf-ctrl" style="cursor:pointer;">
          <input id="mf-chk-switchers" type="checkbox" />
          <span>Changed Group Only</span>
          <button type="button" class="mf-tip-btn" data-tip="Highlights the 118 countries that moved into a different primary climate and energy group between 1990 and 2025.">?</button>
        </label>
      </div>

      <div class="mf-canvas-stage" id="mf-deck-stage">
        <div class="mf-canvas-caption" id="mf-stage-caption">
          Click a country marker to inspect its path · Scroll to zoom · Drag to pan
        </div>
      </div>

      <div class="mf-guide-bar">
        <div class="mf-guide-summary">
          <div>
            <strong>How to read this map:</strong> Each marker shows one country in the selected year across <strong>897 climate, energy, and building indicators</strong>. Nearby countries have more similar profiles. Larger markers indicate more measured data.
          </div>
          <div style="display:flex;align-items:center;gap:8px;">
            <span id="mf-arrow-telemetry" class="mf-telemetry">Loading Arrow tiles...</span>
            <button type="button" id="mf-toggle-guide" class="mf-btn mf-btn-subtle" aria-expanded="false" aria-controls="mf-guide-drawer">Plain-Language Guide ▾</button>
          </div>
        </div>
        <div id="mf-guide-drawer" class="mf-guide-cards" hidden>
          <div class="mf-guide-card">
            <h4>1. Dots, Trails &amp; Groups</h4>
            <p>Countries that sit near each other share similar energy, climate, and building traits (for example, clean electric grids with strict building codes, or hot, dry countries with high cooling use). Press <b>Play</b> or drag the <b>Year</b> slider to watch countries move from 1970 to 2026.</p>
          </div>
          <div class="mf-guide-card">
            <h4>2. What "What-If Scenario (Instant Out-of-Sample Projection)" Means</h4>
            <p>Most mapping tools arrange all 11,115 country-year points like connected springs, so testing one new scenario normally means rebuilding the whole map from scratch. Here, a trained neural network (<b>Parametric UMAP</b>) learned a direct formula to place new scenarios on the map in <b>under 1 millisecond</b> without recalculating the rest of the world—and it moves live as you change years or countries.</p>
          </div>
          <div class="mf-guide-card">
            <h4>3. Measured Data vs. Estimates</h4>
            <p>Not every country reports every indicator each year. Marker size shows <b>Measured Data</b> coverage, and missing gaps are smoothed across nearby years so sudden reporting changes do not cause fake jumps. Driver cards clearly mark <b>Measured</b> before/after values versus <b>Estimated trend</b> shifts.</p>
          </div>
        </div>
      </div>

      <aside class="mf-rail-left">
        <div class="mf-sec-hdr">
          <span>Selected Country / Scope</span>
          <button type="button" class="mf-tip-btn" data-tip="Pick Global, any UN World Region, any Climate & Energy Cluster, or any of the 195 sovereign countries—or click any marker on the map!">?</button>
        </div>
        <select id="mf-country-select" class="mf-select" style="width:100%;margin-bottom:12px;" aria-label="Selected Country"></select>

        <div class="mf-sec-hdr">
          <span>Climate &amp; Energy Groups (2025)</span>
          <button type="button" class="mf-tip-btn" data-tip="Shows the share of 195 countries in each group in 2025. Groups G10 and higher have a light center in 2D and a dark band in 3D. Click a group to jump to an example country.">?</button>
        </div>
        <div id="mf-regime-legend"></div>

        <div class="mf-whatif-panel">
          <div class="mf-sec-hdr" style="border-bottom:none;padding-bottom:0;margin-bottom:2px;">
            <span><strong>Test a What-If Scenario</strong></span>
            <button type="button" class="mf-tip-btn" data-tip="Technical name: Streaming Out-of-Sample (OOS) Projection without Refitting. Adjust any indicator or click a preset below to see where the selected country would move right away—and watch the ★ What-If marker follow your country dynamically across years!">?</button>
          </div>
          <div class="mf-whatif-note">
            See how changing indicators would move the selected country on the map right away—without recalculating the other 11,115 points.
          </div>
          <label for="mf-oos-ind" style="font-size:11.5px;color:var(--color-muted);display:block;margin-bottom:3px;">Indicator to adjust:</label>
          <select id="mf-oos-ind" class="mf-select" style="width:100%;margin-bottom:8px;font-size:12px;"></select>

          <div style="display:flex;justify-content:space-between;font-size:11.5px;color:var(--color-muted);margin-bottom:2px;">
            <label for="mf-oos-slider">Change amount:</label>
            <span id="mf-oos-slider-lbl" style="font-family:var(--font-mono);color:var(--color-ink);">0.0 (No change)</span>
          </div>
          <input id="mf-oos-slider" type="range" min="-3" max="3" step="0.25" value="0" style="width:100%;accent-color:var(--color-action);" />
          <div style="display:flex;justify-content:space-between;font-size:10.5px;color:var(--color-muted);margin-bottom:6px;">
            <span>Much lower (−3)</span>
            <span>Current (0)</span>
            <span>Much higher (+3)</span>
          </div>

          <div style="font-size:11px;color:var(--color-muted);margin-top:6px;">Or try a multi-indicator scenario:</div>
          <div class="mf-preset-row">
            <button type="button" id="mf-preset-clean" class="mf-preset-btn">⚡ Clean Grid &amp; Solar Boom</button>
            <button type="button" id="mf-preset-buildings" class="mf-preset-btn">🏠 Net-Zero Buildings Push</button>
            <button type="button" id="mf-preset-clear" class="mf-preset-btn">Reset</button>
          </div>
          <div id="mf-oos-live-box" hidden class="mf-whatif-live" aria-live="polite"></div>
        </div>
      </aside>

      <aside class="mf-rail-right">
        <div id="mf-insp-title" style="font-size:18px;font-weight:400;letter-spacing:-0.02em;">Loading...</div>
        <div id="mf-insp-sub" style="font-size:12.5px;color:var(--color-muted);margin-top:2px;"></div>

        <div class="mf-kpi-row">
          <div class="mf-kpi">
            <div class="mf-kpi-top">
              <span>Measured Data</span>
              <button type="button" class="mf-tip-btn" data-tip="Percentage of weighted indicator topics that have direct reported data for this country in this year. Larger markers on the map have more measured data.">?</button>
            </div>
            <div id="mf-kpi-cov" class="mf-kpi-val">—</div>
          </div>
          <div class="mf-kpi">
            <div class="mf-kpi-top">
              <span>Uncertainty</span>
              <button type="button" class="mf-tip-btn" data-tip="Estimated uncertainty of this country's position in this year (Posterior SD). Lower numbers (around 0.25) mean strong direct data; higher numbers (above 0.55) mean many values had to be estimated from nearby years.">?</button>
            </div>
            <div id="mf-kpi-sd" class="mf-kpi-val">—</div>
          </div>
          <div class="mf-kpi">
            <div class="mf-kpi-top">
              <span>Yearly Shift</span>
              <button type="button" class="mf-tip-btn" data-tip="How far this country's overall 32-dimension profile moved since the previous year. Large shifts highlight rapid energy, policy, or climate changes.">?</button>
            </div>
            <div id="mf-kpi-step" class="mf-kpi-val">—</div>
          </div>
        </div>

        <div class="mf-sec-hdr">
          <span id="mf-step-hdr">What Pushed This Country (2024 → 2025)?</span>
          <button type="button" class="mf-tip-btn" data-tip="Shows the indicators most aligned with this single-year step on the map, calculated via (z_t − z_{t−1}) · V_k. Cards labeled '✓ Measured' display actual reported figures before and after.">?</button>
        </div>
        <div id="mf-step-list"></div>

        <div class="mf-sec-hdr" style="margin-top:14px;">
          <span id="mf-win-hdr">Long-Term Shift (2000 → 2025)</span>
          <button type="button" class="mf-tip-btn" data-tip="Compares this country's overall profile between two milestone years across all 10 climate topics and surfaces the biggest underlying indicator changes.">?</button>
        </div>
        <div style="display:flex;align-items:center;gap:6px;margin-bottom:8px;font-size:12px;">
          <label for="mf-win-y0" style="color:var(--color-muted)">Compare:</label>
          <select id="mf-win-y0" class="mf-select" style="padding:3px 6px;font-size:12px;">
            <option value="1990">1990</option>
            <option value="2000" selected>2000</option>
            <option value="2010">2010</option>
            <option value="2015">2015</option>
            <option value="2020">2020</option>
          </select>
          <span>to</span>
          <select id="mf-win-y1" class="mf-select" style="padding:3px 6px;font-size:12px;">
            <option value="2015">2015</option>
            <option value="2020">2020</option>
            <option value="2024">2024</option>
            <option value="2025" selected>2025</option>
          </select>
        </div>
        <div id="mf-dom-bars" style="margin-bottom:10px;"></div>
        <div id="mf-win-drivers"></div>
      </aside>
    </div>
  `;

  // Wire unclipped floating tooltip events
  const showTip = (btn) => {
    const txt = btn.getAttribute('data-tip');
    if (!txt) return;
    tipEl.textContent = txt;
    tipEl.style.display = 'block';
    const rect = btn.getBoundingClientRect();
    const tw = Math.min(310, window.innerWidth - 24);
    let left = rect.left + rect.width / 2 - tw / 2;
    left = Math.max(12, Math.min(window.innerWidth - tw - 12, left));
    let top = rect.bottom + 8;
    if (top + 110 > window.innerHeight) top = Math.max(12, rect.top - 105);
    tipEl.style.left = `${left}px`;
    tipEl.style.top = `${top}px`;
  };
  const hideTip = () => { tipEl.style.display = 'none'; };
  container.querySelectorAll('.mf-tip-btn').forEach(btn => {
    btn.addEventListener('mouseenter', () => showTip(btn));
    btn.addEventListener('mouseleave', hideTip);
    btn.addEventListener('focus', () => showTip(btn));
    btn.addEventListener('blur', hideTip);
    btn.addEventListener('click', e => {
      e.preventDefault();
      e.stopPropagation();
      if (tipEl.style.display === 'block' && tipEl.textContent === btn.getAttribute('data-tip')) hideTip();
      else showTip(btn);
    });
  });

  const q = sel => container.querySelector(sel);

  q('#mf-toggle-guide').addEventListener('click', e => {
    const dr = q('#mf-guide-drawer');
    const open = dr.hasAttribute('hidden');
    if (open) dr.removeAttribute('hidden');
    else dr.setAttribute('hidden', '');
    e.currentTarget.setAttribute('aria-expanded', String(open));
    e.currentTarget.textContent = open ? 'Hide Guide ▴' : 'Plain-Language Guide ▾';
  });

  const state = {
    manifest: null,
    oosWeights: null,
    indicators: [],         // length M, each has v: Float32Array(32)
    zLatent: null,          // Float32Array(11115 * 32)
    pointsByRow: [],
    pointsByYear: new Map(),
    trajectories: [],
    trajByIso: new Map(),
    aggTrajByKey: new Map(),
    aggRegionTrajs: [],
    aggClusterTrajs: [],
    aggOverlayMode: 'regions',
    edgesByYear: new Map(),
    edgesLoaded: false,
    regionDriverCache: new Map(), // region_slug -> Map(iso3 -> Map(year_to -> drivers[]))
    milestonePhys: new Map(),     // `${cIdx}_${yr}_${col}` -> number
    viewMode: 'pumap2d',
    colorMode: 'primary',
    eraY0: 1970,
    eraY1: 2026,
    loadedEraTiles: new Set(['all']),
    currentYear: 2025,
    playing: false,
    showTrails: true,
    showEdges: false,
    onlySwitchers: false,
    selectedIso: 'CAN',
    winY0: 2000,
    winY1: 2025,
    activePerturbs: [],     // empty = no What-If marker shown; non-empty = dynamically tracks (selectedIso, currentYear)!
    activeScenarioLabel: '',
    dzOos32: null,          // cached 32D offset vector for activePerturbs
    oosLive: null,          // dynamically recomputed for current (selectedIso, currentYear)!
    tileStats: { bytes: 0, decodeMs: 0, tiles: 0 },
  };

  let deckgl = null;
  let animFrame = null;
  let lastTick = 0;

  function updateTelemetry() {
    const el = q('#mf-arrow-telemetry');
    if (!el) return;
    el.textContent = `${state.tileStats.tiles} Arrow tiles · ${(state.tileStats.bytes / 1024).toFixed(0)} KB · ${state.tileStats.decodeMs.toFixed(1)} ms decode`;
  }

  async function loadArrow(relPath) {
    const res = await fetch(`${baseUrl}/${relPath}`);
    if (!res.ok) throw new Error(`Failed loading ${relPath}: ${res.status}`);
    const buf = await res.arrayBuffer();
    const t0 = performance.now();
    const table = tableFromIPC(new Uint8Array(buf));
    state.tileStats.decodeMs += (performance.now() - t0);
    state.tileStats.bytes += buf.byteLength;
    state.tileStats.tiles += 1;
    updateTelemetry();
    return table;
  }

  // Fetch manifest + OOS weights + core Arrow tiles in parallel
  const [manifestRes, oosRes, ptsTbl, trajTbl, zTbl, indTbl, msTbl] = await Promise.all([
    fetch(`${baseUrl}/tiles/manifest.json`).then(r => r.json()),
    fetch(`${baseUrl}/tiles/oos_model_weights.json`).then(r => r.json()),
    loadArrow('tiles/points_all.arrow'),
    loadArrow('tiles/trajectories_195.arrow'),
    loadArrow('tiles/latent_z32.arrow'),
    loadArrow('tiles/indicators_v32.arrow'),
    loadArrow('tiles/milestone_physical.arrow'),
  ]);
  state.manifest = manifestRes;
  state.oosWeights = oosRes;

  const D = Number(oosRes.d || 64);
  state.latentDim = D;

  // Decode D-dimensional latent matrix (64D canonical manifold)
  const nRows = zTbl.numRows;
  const zFlat = new Float32Array(nRows * D);
  const rIdxCol = zTbl.getChild('row_idx');
  const zCols = Array.from({ length: D }, (_, k) => zTbl.getChild(`z${k}`));
  for (let i = 0; i < nRows; i++) {
    const r = Number(rIdxCol.get(i));
    const base = r * D;
    for (let k = 0; k < D; k++) zFlat[base + k] = Number(zCols[k].get(i));
  }
  state.zLatent = zFlat;

  // Decode indicators + D-dimensional loadings V_als
  const nInds = indTbl.numRows;
  const vCols = Array.from({ length: D }, (_, k) => indTbl.getChild(`v${k}`));
  const inds = new Array(nInds);
  for (let i = 0; i < nInds; i++) {
    const cIdx = Number(indTbl.getChild('col_idx').get(i));
    const vVec = new Float64Array(D);
    for (let k = 0; k < D; k++) vVec[k] = Number(vCols[k].get(i));
    inds[cIdx] = {
      col_idx: cIdx,
      ind_key: String(indTbl.getChild('ind_key').get(i)),
      name: String(indTbl.getChild('name').get(i)),
      unit: String(indTbl.getChild('unit').get(i) || ''),
      domain: String(indTbl.getChild('climate_domain').get(i)),
      n_countries: Number(indTbl.getChild('n_countries_obs').get(i)),
      n_obs: Number(indTbl.getChild('n_obs_total').get(i)),
      alpha: Number(indTbl.getChild('mfa_alpha_weight').get(i)),
      v: vVec,
    };
  }
  state.indicators = inds;

  // Decode milestone physical lookup
  const mcCol = msTbl.getChild('country_idx');
  const myCol = msTbl.getChild('year');
  const miCol = msTbl.getChild('col_idx');
  const mvCol = msTbl.getChild('raw_val');
  for (let i = 0; i < msTbl.numRows; i++) {
    state.milestonePhys.set(`${mcCol.get(i)}_${myCol.get(i)}_${miCol.get(i)}`, Number(mvCol.get(i)));
  }

  // Decode points_all.arrow
  const pCols = {};
  for (const f of ptsTbl.schema.fields) pCols[f.name] = ptsTbl.getChild(f.name);
  const pts = new Array(ptsTbl.numRows);
  for (let y = 1970; y <= 2026; y++) state.pointsByYear.set(y, []);
  for (let i = 0; i < ptsTbl.numRows; i++) {
    const p = {
      row_idx: Number(pCols.row_idx.get(i)),
      country_idx: Number(pCols.country_idx.get(i)),
      year_idx: Number(pCols.year_idx.get(i)),
      iso3: String(pCols.iso3.get(i)),
      country_name: String(pCols.country_name.get(i)),
      m49_region: String(pCols.m49_region.get(i)),
      income_level: String(pCols.income_level.get(i)),
      year: Number(pCols.year.get(i)),
      n_obs_direct: Number(pCols.n_obs_direct.get(i)),
      obs_coverage_mfa: Number(pCols.obs_coverage_mfa.get(i)),
      domain_coverage_count: Number(pCols.domain_coverage_count.get(i)),
      latent_posterior_sd: Number(pCols.latent_posterior_sd.get(i)),
      latent_step_norm: Number(pCols.latent_step_norm.get(i)),
      regime_coarse: Number(pCols.regime_coarse.get(i)),
      regime_primary: Number(pCols.regime_primary.get(i)),
      regime_fine: Number(pCols.regime_fine.get(i)),
      hdbscan_cluster: Number(pCols.hdbscan_cluster.get(i)),
      is_regime_switch_step: Boolean(pCols.is_regime_switch_step.get(i)),
      x_pumap2d: Number(pCols.x_pumap2d.get(i)),
      y_pumap2d: Number(pCols.y_pumap2d.get(i)),
      x_pumap3d: Number(pCols.x_pumap3d.get(i)),
      y_pumap3d: Number(pCols.y_pumap3d.get(i)),
      z_pumap3d: Number(pCols.z_pumap3d.get(i)),
      x_aligned2d: Number(pCols.x_aligned2d.get(i)),
      y_aligned2d: Number(pCols.y_aligned2d.get(i)),
      x_mfa: Number(pCols.x_mfa.get(i)),
      y_mfa: Number(pCols.y_mfa.get(i)),
      z_mfa: Number(pCols.z_mfa.get(i)),
    };
    pts[p.row_idx] = p;
    state.pointsByYear.get(p.year).push(p);
  }
  state.pointsByRow = pts;

  // Decode trajectories_195.arrow
  for (let i = 0; i < trajTbl.numRows; i++) {
    const r = trajTbl.get(i);
    const t = {
      country_idx: Number(r.country_idx),
      iso3: String(r.iso3),
      country_name: String(r.country_name),
      m49_region: String(r.m49_region),
      income_level: String(r.income_level),
      switched_1990_2025: Boolean(r.switched_1990_2025),
      years: Array.from(r.years).map(Number),
      x_pumap2d: Array.from(r.x_pumap2d).map(Number),
      y_pumap2d: Array.from(r.y_pumap2d).map(Number),
      x_pumap3d: Array.from(r.x_pumap3d).map(Number),
      y_pumap3d: Array.from(r.y_pumap3d).map(Number),
      z_pumap3d: Array.from(r.z_pumap3d).map(Number),
      x_aligned2d: Array.from(r.x_aligned2d).map(Number),
      y_aligned2d: Array.from(r.y_aligned2d).map(Number),
      x_mfa: Array.from(r.x_mfa).map(Number),
      y_mfa: Array.from(r.y_mfa).map(Number),
      z_mfa: Array.from(r.z_mfa).map(Number),
      regimes: Array.from(r.regimes).map(Number),
    };
    state.trajectories.push(t);
    state.trajByIso.set(t.iso3, t);
  }
  for (const p of state.pointsByRow) {
    if (p) p.switched_1990_2025 = state.trajByIso.get(p.iso3)?.switched_1990_2025 || false;
  }

  // Synthesize Global, 5 UN Regional, and 2025 Manifold Cluster trajectories + 64D latent centroids across 1970–2026
  function buildAggregateTraj(key, shortLabel, fullName, aggKind, memberTrajs, rgbTuple) {
    const nM = Math.max(1, memberTrajs.length);
    const years = Array.from({ length: 57 }, (_, yi) => 1970 + yi);
    const x_pumap2d = new Array(57).fill(0);
    const y_pumap2d = new Array(57).fill(0);
    const x_pumap3d = new Array(57).fill(0);
    const y_pumap3d = new Array(57).fill(0);
    const z_pumap3d = new Array(57).fill(0);
    const x_aligned2d = new Array(57).fill(0);
    const y_aligned2d = new Array(57).fill(0);
    const x_mfa = new Array(57).fill(0);
    const y_mfa = new Array(57).fill(0);
    const z_mfa = new Array(57).fill(0);
    const regimes = new Array(57).fill(0);
    const zMean = new Float32Array(57 * D);
    const covByYr = new Float32Array(57);
    const sdByYr = new Float32Array(57);
    const stepByYr = new Float32Array(57);
    const directByYr = new Float32Array(57);

    for (let yi = 0; yi < 57; yi++) {
      const regCounts = new Map();
      for (const mt of memberTrajs) {
        x_pumap2d[yi] += mt.x_pumap2d[yi] / nM;
        y_pumap2d[yi] += mt.y_pumap2d[yi] / nM;
        x_pumap3d[yi] += mt.x_pumap3d[yi] / nM;
        y_pumap3d[yi] += mt.y_pumap3d[yi] / nM;
        z_pumap3d[yi] += mt.z_pumap3d[yi] / nM;
        x_aligned2d[yi] += mt.x_aligned2d[yi] / nM;
        y_aligned2d[yi] += mt.y_aligned2d[yi] / nM;
        x_mfa[yi] += mt.x_mfa[yi] / nM;
        y_mfa[yi] += mt.y_mfa[yi] / nM;
        z_mfa[yi] += mt.z_mfa[yi] / nM;
        const rg = mt.regimes[yi];
        regCounts.set(rg, (regCounts.get(rg) || 0) + 1);

        const rowOff = (mt.country_idx * 57 + yi) * D;
        const zBase = yi * D;
        for (let k = 0; k < D; k++) zMean[zBase + k] += state.zLatent[rowOff + k] / nM;

        const pt = state.pointsByRow[mt.country_idx * 57 + yi];
        if (pt) {
          covByYr[yi] += pt.obs_coverage_mfa / nM;
          sdByYr[yi] += pt.latent_posterior_sd / nM;
          directByYr[yi] += pt.n_obs_direct / nM;
        }
      }
      let bestR = 0, bestC = -1;
      for (const [rId, cnt] of regCounts.entries()) {
        if (cnt > bestC) { bestC = cnt; bestR = rId; }
      }
      regimes[yi] = bestR;
      if (yi > 0) {
        let s2 = 0;
        const bPrev = (yi - 1) * D, bCurr = yi * D;
        for (let k = 0; k < D; k++) {
          const d = zMean[bCurr + k] - zMean[bPrev + k];
          s2 += d * d;
        }
        stepByYr[yi] = Math.sqrt(s2);
      }
    }

    return {
      isAggregate: true,
      aggKind,
      iso3: key,
      shortLabel,
      country_name: fullName,
      m49_region: aggKind === 'global' ? 'World (All 5 UN Regions)' : (aggKind === 'region' ? 'UN World Region' : '64D Manifold Cluster'),
      income_level: `${nM} countries`,
      n_members: nM,
      rgb: rgbTuple,
      years,
      x_pumap2d, y_pumap2d,
      x_pumap3d, y_pumap3d, z_pumap3d,
      x_aligned2d, y_aligned2d,
      x_mfa, y_mfa, z_mfa,
      regimes,
      zMean,
      covByYr,
      sdByYr,
      stepByYr,
      directByYr,
    };
  }

  const globalAgg = buildAggregateTraj('GLOBAL', '◆ GLOBAL', 'Global Benchmark (All Countries)', 'global', state.trajectories, MINERAL_EXPANDED[8]);
  state.aggTrajByKey.set('GLOBAL', globalAgg);

  const regColorIdx = { Europe: 0, Asia: 9, Americas: 2, Africa: 3, Oceania: 7 };
  for (const rName of ['Europe', 'Asia', 'Americas', 'Africa', 'Oceania']) {
    const members = state.trajectories.filter(t => t.m49_region === rName);
    if (members.length) {
      const rt = buildAggregateTraj(`REG:${rName}`, `◆ ${rName.toUpperCase()}`, `${rName} (UN Region)`, 'region', members, MINERAL_EXPANDED[regColorIdx[rName] ?? 0]);
      state.aggRegionTrajs.push(rt);
      state.aggTrajByKey.set(rt.iso3, rt);
    }
  }

  const clustBuckets = new Map();
  for (const t of state.trajectories) {
    const g25 = t.regimes[55]; // 2025 canonical cohort
    if (!clustBuckets.has(g25)) clustBuckets.set(g25, []);
    clustBuckets.get(g25).push(t);
  }
  const sortedClusterGids = Array.from(clustBuckets.keys()).sort((a, b) => (clustBuckets.get(b).length - clustBuckets.get(a).length) || (a - b));
  sortedClusterGids.forEach((gid) => {
    const members = clustBuckets.get(gid);
    const rawLbl = state.manifest.regimes_primary[gid]?.label || `Group ${gid}`;
    const cleanLbl = rawLbl.replace(/^R\d+:\s*/, '');
    const ct = buildAggregateTraj(`CLUST:G${gid}`, `◆ G${gid}`, `G${gid}: ${cleanLbl}`, 'cluster', members, MINERAL_EXPANDED[gid % 10]);
    state.aggClusterTrajs.push(ct);
    state.aggTrajByKey.set(ct.iso3, ct);
  });

  async function ensureRegionDriversLoaded(iso3) {
    const slug = state.oosWeights.iso_to_region_slug[iso3] || 'americas';
    if (state.regionDriverCache.has(slug)) return;
    const shardInfo = state.oosWeights.region_driver_shards[slug];
    if (!shardInfo) return;
    const tbl = await loadArrow(`tiles/${shardInfo.file}`);
    const regMap = new Map();
    const cIso = tbl.getChild('iso3');
    const cYTo = tbl.getChild('year_to');
    const cRank = tbl.getChild('driver_rank');
    const cCol = tbl.getChild('col_idx');
    const cDz = tbl.getChild('dz_dot_vk');
    const cMfa = tbl.getChild('mfa_weighted_score');
    const cVp = tbl.getChild('val_prev');
    const cVc = tbl.getChild('val_curr');
    const cObs = tbl.getChild('obs_status_pair');

    for (let i = 0; i < tbl.numRows; i++) {
      const iso = String(cIso.get(i));
      const yTo = Number(cYTo.get(i));
      let mIso = regMap.get(iso);
      if (!mIso) { mIso = new Map(); regMap.set(iso, mIso); }
      let arr = mIso.get(yTo);
      if (!arr) { arr = []; mIso.set(yTo, arr); }
      const colIdx = Number(cCol.get(i));
      const vp = cVp.get(i);
      const vc = cVc.get(i);
      arr.push({
        rank: Number(cRank.get(i)),
        col_idx: colIdx,
        dz_dot_vk: Number(cDz.get(i)),
        mfa_score: Number(cMfa.get(i)),
        val_prev: vp !== null && !Number.isNaN(Number(vp)) ? Number(vp) : null,
        val_curr: vc !== null && !Number.isNaN(Number(vc)) ? Number(vc) : null,
        obs_pair: Number(cObs.get(i)),
      });
    }
    state.regionDriverCache.set(slug, regMap);
  }

  async function ensureEdgesLoaded() {
    if (state.edgesLoaded) return;
    const tbl = await loadArrow('tiles/edges_compact.arrow');
    const cu = tbl.getChild('u_row');
    const cv = tbl.getChild('v_row');
    const cy = tbl.getChild('u_year');
    const cw = tbl.getChild('weight');
    for (let y = 1970; y <= 2026; y++) state.edgesByYear.set(y, []);
    for (let i = 0; i < tbl.numRows; i++) {
      const yr = Number(cy.get(i));
      const u = state.pointsByRow[Number(cu.get(i))];
      const v = state.pointsByRow[Number(cv.get(i))];
      if (u && v && state.edgesByYear.has(yr)) {
        state.edgesByYear.get(yr).push({ u, v, weight: Number(cw.get(i)) });
      }
    }
    state.edgesLoaded = true;
  }

  function is3D() {
    return state.viewMode === 'pumap3d' || state.viewMode === 'mfa3d';
  }

  function ptPos(obj, idx = null) {
    const m = state.viewMode;
    if (idx === null) {
      if (m === 'pumap2d') return [obj.x_pumap2d, obj.y_pumap2d, 0];
      if (m === 'pumap3d') return [obj.x_pumap3d, obj.y_pumap3d, obj.z_pumap3d];
      if (m === 'aligned2d') return [obj.x_aligned2d, obj.y_aligned2d, 0];
      return [obj.x_mfa, obj.y_mfa, obj.z_mfa];
    } else {
      if (m === 'pumap2d') return [obj.x_pumap2d[idx], obj.y_pumap2d[idx], 0];
      if (m === 'pumap3d') return [obj.x_pumap3d[idx], obj.y_pumap3d[idx], obj.z_pumap3d[idx]];
      if (m === 'aligned2d') return [obj.x_aligned2d[idx], obj.y_aligned2d[idx], 0];
      return [obj.x_mfa[idx], obj.y_mfa[idx], obj.z_mfa[idx]];
    }
  }

  // Interpolate selected country's exact trajectory position at fractional year t (1970..2026)
  function interpTrajPos(traj, yearFloat) {
    const f = Math.max(0, Math.min(56, yearFloat - 1970));
    const i0 = Math.floor(f);
    const i1 = Math.min(56, i0 + 1);
    const tau = f - i0;
    const p0 = ptPos(traj, i0);
    const p1 = ptPos(traj, i1);
    return [
      p0[0] + tau * (p1[0] - p0[0]),
      p0[1] + tau * (p1[1] - p0[1]),
      p0[2] + tau * (p1[2] - p0[2]),
    ];
  }

  // --- Real-time Dynamic Client-Side What-If (OOS) Engine (Arbitrary Rank D = 64) ---
  function updateScenarioDeltaVector() {
    if (!state.activePerturbs || state.activePerturbs.length === 0) {
      state.dzOos32 = null;
      state.oosLive = null;
      q('#mf-oos-live-box').setAttribute('hidden', '');
      return;
    }
    const H = state.oosWeights.H_bar.map(row => row.slice());
    const rhs = new Float64Array(D);
    for (const p of state.activePerturbs) {
      const ind = state.indicators[p.col_idx];
      if (!ind) continue;
      const wAdd = 1.6 * ind.alpha;
      const v = ind.v;
      for (let r = 0; r < D; r++) {
        rhs[r] += wAdd * p.delta_z * v[r];
        const vr = wAdd * v[r];
        for (let c = 0; c < D; c++) H[r][c] += vr * v[c];
      }
    }
    state.dzOos32 = solveLinear32(H, rhs);
    recomputeLiveWhatIf();
  }

  function recomputeLiveWhatIf() {
    if (!state.dzOos32) {
      state.oosLive = null;
      return;
    }
    const t0 = performance.now();
    const traj = state.trajByIso.get(state.selectedIso) || state.aggTrajByKey.get(state.selectedIso);
    if (!traj) return;
    const f = Math.max(0, Math.min(56, state.currentYear - 1970));
    const i0 = Math.floor(f);
    const i1 = Math.min(56, i0 + 1);
    const tau = f - i0;

    const zBase = new Float64Array(D);
    const zOos = new Float64Array(D);
    let disp2 = 0;
    if (traj.isAggregate) {
      const b0 = i0 * D, b1 = i1 * D;
      for (let k = 0; k < D; k++) {
        zBase[k] = traj.zMean[b0 + k] * (1 - tau) + traj.zMean[b1 + k] * tau;
        zOos[k] = zBase[k] + state.dzOos32[k];
        disp2 += state.dzOos32[k] * state.dzOos32[k];
      }
    } else {
      const cIdx = traj.country_idx;
      const b0 = (cIdx * 57 + i0) * D;
      const b1 = (cIdx * 57 + i1) * D;
      for (let k = 0; k < D; k++) {
        zBase[k] = state.zLatent[b0 + k] * (1 - tau) + state.zLatent[b1 + k] * tau;
        zOos[k] = zBase[k] + state.dzOos32[k];
        disp2 += state.dzOos32[k] * state.dzOos32[k];
      }
    }

    const w = state.oosWeights;
    const anchorPos = interpTrajPos(traj, state.currentYear);
    let oosPos;
    if (state.viewMode === 'pumap3d') {
      const b3 = forwardPumap(zBase, w.z_std_scale, w.pumap3d, w.p3d_lo, w.p3d_hi);
      const o3 = forwardPumap(zOos, w.z_std_scale, w.pumap3d, w.p3d_lo, w.p3d_hi);
      oosPos = [anchorPos[0] + (o3[0] - b3[0]), anchorPos[1] + (o3[1] - b3[1]), anchorPos[2] + (o3[2] - b3[2])];
    } else if (state.viewMode === 'mfa3d') {
      const dx = 200.0 * state.dzOos32[0] / Math.max(w.mfa_hi[0] - w.mfa_lo[0], 1e-6);
      const dy = 200.0 * state.dzOos32[1] / Math.max(w.mfa_hi[1] - w.mfa_lo[1], 1e-6);
      const dz = 200.0 * state.dzOos32[2] / Math.max(w.mfa_hi[2] - w.mfa_lo[2], 1e-6);
      oosPos = [anchorPos[0] + dx, anchorPos[1] + dy, anchorPos[2] + dz];
    } else {
      const b2 = forwardPumap(zBase, w.z_std_scale, w.pumap2d, w.p2d_lo, w.p2d_hi);
      const o2 = forwardPumap(zOos, w.z_std_scale, w.pumap2d, w.p2d_lo, w.p2d_hi);
      oosPos = [anchorPos[0] + (o2[0] - b2[0]), anchorPos[1] + (o2[1] - b2[1]), 0];
    }

    let zNorm = 0;
    for (let k = 0; k < D; k++) zNorm += zOos[k] * zOos[k];
    zNorm = Math.sqrt(Math.max(zNorm, 1e-12));

    let bestReg = 0;
    let bestRegSim = -2;
    for (let r = 0; r < w.regime_centroids.length; r++) {
      const rc = w.regime_centroids[r];
      let dot = 0, rcN = 0;
      for (let k = 0; k < D; k++) { dot += zOos[k] * rc[k]; rcN += rc[k] * rc[k]; }
      const sim = dot / (zNorm * Math.sqrt(Math.max(rcN, 1e-12)));
      if (sim > bestRegSim) { bestRegSim = sim; bestReg = r; }
    }

    const yrInt = Math.round(state.currentYear);
    const peers = [];
    const yrPts = state.pointsByYear.get(yrInt) || [];
    for (const p of yrPts) {
      if (p.iso3 === state.selectedIso) continue;
      const off = p.row_idx * D;
      let dot = 0, pN = 0;
      for (let k = 0; k < D; k++) {
        const pv = state.zLatent[off + k];
        dot += zOos[k] * pv;
        pN += pv * pv;
      }
      const sim = dot / (zNorm * Math.sqrt(Math.max(pN, 1e-12)));
      peers.push({ iso3: p.iso3, name: p.country_name, sim });
    }
    peers.sort((a, b) => b.sim - a.sim);

    const baseReg = traj.regimes[Math.round(f)];
    const elapsedMs = performance.now() - t0;
    state.oosLive = {
      iso3: state.selectedIso,
      country_name: traj.country_name,
      year: yrInt,
      baseRegime: baseReg,
      oosRegime: bestReg,
      switched: bestReg !== baseReg,
      disp32d: Math.sqrt(disp2),
      anchorPos,
      oosPos,
      peers: peers.slice(0, 3),
      elapsedMs,
    };

    const box = q('#mf-oos-live-box');
    box.removeAttribute('hidden');
    const regName = state.manifest.regimes_primary[bestReg]?.label || `G${bestReg}`;
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;gap:6px;">
        <strong>★ ${traj.country_name} (${yrInt}) What-If</strong>
        <span style="font-family:var(--font-mono);font-size:11px;color:var(--color-muted);">${elapsedMs.toFixed(2)} ms</span>
      </div>
      <div style="margin-top:3px;">
        Group: <b>G${baseReg} → G${bestReg}</b> ${state.oosLive.switched ? '<span class="mf-pill mf-pill-grow">✓ Group Shift</span>' : '<span style="color:var(--color-muted)">(stays in group)</span>'}
      </div>
      <div style="font-size:11.5px;color:var(--color-muted);margin-top:2px;">${regName.replace(/^R\d+:\s*/, '')}</div>
      <div style="font-size:11.5px;margin-top:4px;">
        Closest peers in ${yrInt}: <b>${state.oosLive.peers.map(p => `${p.iso3} (${(p.sim * 100).toFixed(0)}%)`).join(', ')}</b>
      </div>
    `;
  }

  function nodeColor(pt, alpha = 235) {
    let rgb;
    if (state.colorMode === 'primary') {
      rgb = MINERAL_EXPANDED[Math.abs(pt.regime_primary) % 10];
    } else if (state.colorMode === 'coarse') {
      rgb = MINERAL_EXPANDED[Math.abs(pt.regime_coarse) % 10];
    } else if (state.colorMode === 'fine') {
      rgb = MINERAL_EXPANDED[Math.abs(pt.regime_fine) % 10];
    } else if (state.colorMode === 'hdbscan') {
      rgb = pt.hdbscan_cluster < 0 ? [148, 151, 142] : MINERAL_EXPANDED[pt.hdbscan_cluster % 10];
    } else {
      rgb = coverageBandColor(pt.obs_coverage_mfa);
    }
    const a = (state.onlySwitchers && !pt.switched_1990_2025 && pt.iso3 !== state.selectedIso) ? 45 : alpha;
    return [rgb[0], rgb[1], rgb[2], a];
  }

  function countryRadius({ pt }) {
    const radius = 4.5 + 9.5 * Math.sqrt(Math.max(0.02, pt.obs_coverage_mfa));
    return pt.iso3 === state.selectedIso ? radius + 4 : radius;
  }

  function markerLayer({ id, data, getRadius, getColor, getLineColor, getLineWidth, onClick, mesh = MARKER_SPHERE }) {
    const common = { id, data, getPosition: d => d.pos, pickable: Boolean(onClick), onClick };
    if (is3D()) {
      return new SimpleMeshLayer({
        ...common,
        id: `${id}-spheres`,
        mesh,
        getColor,
        getScale: d => {
          const radius = typeof getRadius === 'function' ? getRadius(d) : getRadius;
          return [radius, radius, radius];
        },
        sizeScale: 0.32,
        material: SPHERE_MATERIAL,
        parameters: { cullMode: 'back' },
      });
    }
    return new ScatterplotLayer({
      ...common,
      stroked: true,
      radiusUnits: 'pixels',
      lineWidthUnits: 'pixels',
      getRadius,
      getFillColor: getColor,
      getLineColor,
      getLineWidth,
    });
  }

  function buildLayers() {
    const yrInt = Math.round(state.currentYear);
    const layers = [];

    // 1. Optional Similar-Country kNN Edges
    if (state.showEdges && state.edgesLoaded) {
      const edges = state.edgesByYear.get(yrInt) || [];
      layers.push(new LineLayer({
        id: 'mf-knn-edges',
        data: edges,
        getSourcePosition: d => ptPos(d.u),
        getTargetPosition: d => ptPos(d.v),
        getColor: d => (d.u.iso3 === state.selectedIso || d.v.iso3 === state.selectedIso)
          ? [40, 43, 41, 195]
          : [133, 120, 84, 55],
        getWidth: d => (d.u.iso3 === state.selectedIso || d.v.iso3 === state.selectedIso) ? 2.2 : 1.0,
        widthUnits: 'pixels',
        updateTriggers: {
          getSourcePosition: [state.viewMode],
          getTargetPosition: [state.viewMode],
          getColor: [state.selectedIso],
          getWidth: [state.selectedIso],
        },
      }));
    }

    // 2. Animated Country Paths (TripsLayer)
    if (state.showTrails) {
      layers.push(new TripsLayer({
        id: 'mf-trips',
        data: state.trajectories,
        getPath: t => t.years.map((_, idx) => ptPos(t, idx)),
        getTimestamps: t => t.years,
        getColor: t => {
          if (t.iso3 === state.selectedIso) return [40, 43, 41];
          const r = t.regimes[Math.min(56, Math.max(0, yrInt - 1970))];
          return MINERAL_EXPANDED[Math.abs(r) % 10];
        },
        opacity: 0.48,
        widthMinPixels: 1.4,
        getWidth: t => t.iso3 === state.selectedIso ? 3.6 : (state.onlySwitchers && !t.switched_1990_2025 ? 0.5 : 1.7),
        widthUnits: 'pixels',
        trailLength: 20,
        currentTime: state.currentYear,
        fadeTrail: true,
        capRounded: true,
        jointRounded: true,
        updateTriggers: {
          getPath: [state.viewMode],
          getColor: [yrInt, state.selectedIso],
          getWidth: [state.selectedIso, state.onlySwitchers],
        },
      }));
    }

    // Selected country or aggregate scope full 1970-2026 path
    const selTraj = state.trajByIso.get(state.selectedIso) || state.aggTrajByKey.get(state.selectedIso);
    if (selTraj) {
      layers.push(new PathLayer({
        id: 'mf-selected-spine',
        data: [selTraj],
        getPath: t => t.years.map((_, idx) => ptPos(t, idx)),
        getColor: [40, 43, 41, 205],
        getWidth: 2.8,
        widthUnits: 'pixels',
        capRounded: true,
        jointRounded: true,
        updateTriggers: { getPath: [state.viewMode, state.selectedIso] },
      }));
    }

    // 3. Country markers, interpolated between years during playback.
    const activeNodes = state.trajectories.map(t => {
      const ptInt = state.pointsByRow[t.country_idx * 57 + Math.min(56, Math.max(0, yrInt - 1970))];
      return { pt: ptInt, pos: interpTrajPos(t, state.currentYear) };
    });

    const banded = d => d.pt.regime_primary >= 10;
    const useBands = is3D() && state.colorMode === 'primary';
    const countryMarkers = {
      id: 'mf-country-markers',
      data: useBands ? activeNodes.filter(d => !banded(d)) : activeNodes,
      getRadius: countryRadius,
      getColor: d => nodeColor(d.pt, is3D() ? 255 : 238),
      getLineColor: d => d.pt.iso3 === state.selectedIso ? [40, 43, 41, 255] : [243, 242, 238, 230],
      getLineWidth: d => d.pt.iso3 === state.selectedIso ? 3.0 : 1.2,
      onClick: info => {
        if (info.object?.pt) selectCountry(info.object.pt.iso3);
      },
    };
    layers.push(markerLayer(countryMarkers));
    if (useBands) {
      layers.push(markerLayer({
        ...countryMarkers,
        id: 'mf-banded-country-markers',
        data: activeNodes.filter(banded),
        mesh: BANDED_SPHERE,
      }));
    }

    // The 2D view uses a light center to distinguish groups that share a color.
    if (!is3D() && state.colorMode === 'primary') {
      const hollowNodes = activeNodes.filter(banded);
      layers.push(new ScatterplotLayer({
        id: 'mf-secondary-cue-dots',
        data: hollowNodes,
        pickable: false,
        filled: true,
        stroked: false,
        radiusUnits: 'pixels',
        getPosition: d => d.pos,
        getRadius: 2.4,
        getFillColor: [243, 242, 238, 245],
      }));
    }

    // 4. Direct ISO3 Labels in Graphite Ink
    const labelNodes = activeNodes.filter(
      d => d.pt.iso3 === state.selectedIso || d.pt.obs_coverage_mfa >= 0.22 ||
           ['CAN','USA','CHN','IND','DEU','BRA','DNK','ARE','CHL','JPN','GBR','ZAF','ETH','AUS','NGA'].includes(d.pt.iso3)
    );
    layers.push(new TextLayer({
      id: 'mf-iso-labels',
      data: labelNodes,
      getPosition: d => d.pos,
      getText: d => d.pt.iso3,
      getSize: d => d.pt.iso3 === state.selectedIso ? 13 : 10.5,
      getColor: d => d.pt.iso3 === state.selectedIso ? [40, 43, 41, 255] : [60, 64, 59, 225],
      getPixelOffset: [0, -13],
      fontFamily: 'ui-monospace, SFMono-Regular, Consolas, monospace',
      fontWeight: 700,
    }));

    // 4b. Global, Regional & Cluster Summary Paths + Clickable Benchmark Markers
    const activeAggList = state.aggOverlayMode === 'regions'
      ? [state.aggTrajByKey.get('GLOBAL'), ...state.aggRegionTrajs].filter(Boolean)
      : (state.aggOverlayMode === 'clusters'
        ? [state.aggTrajByKey.get('GLOBAL'), ...state.aggClusterTrajs.filter(a => a.n_members >= 10 || a.iso3 === state.selectedIso)].filter(Boolean)
        : (state.aggTrajByKey.has(state.selectedIso) ? [state.aggTrajByKey.get(state.selectedIso)] : []));

    if (activeAggList.length > 0) {
      if (state.showTrails) {
        layers.push(new PathLayer({
          id: 'mf-agg-summary-paths',
          data: activeAggList,
          getPath: a => a.years.map((_, idx) => ptPos(a, idx)),
          getColor: a => a.iso3 === state.selectedIso ? [40, 43, 41, 235] : [a.rgb[0], a.rgb[1], a.rgb[2], 185],
          getWidth: a => a.iso3 === state.selectedIso ? 3.4 : (a.aggKind === 'global' ? 2.8 : 2.1),
          widthUnits: 'pixels',
          capRounded: true,
          jointRounded: true,
          updateTriggers: {
            getPath: [state.viewMode],
            getColor: [state.selectedIso],
            getWidth: [state.selectedIso],
          },
        }));
      }
      const aggNodes = activeAggList.map(a => ({
        agg: a,
        year: yrInt,
        pos: interpTrajPos(a, state.currentYear),
      }));
      layers.push(markerLayer({
        id: 'mf-agg-summary-markers',
        data: aggNodes,
        getRadius: d => d.agg.iso3 === state.selectedIso ? 10.5 : (d.agg.aggKind === 'global' ? 9.2 : 7.8),
        getColor: d => [...d.agg.rgb, is3D() ? 255 : 248],
        getLineColor: [40, 43, 41, 255],
        getLineWidth: d => d.agg.iso3 === state.selectedIso ? 3.0 : 2.1,
        onClick: info => {
          if (info.object?.agg) selectCountry(info.object.agg.iso3);
        },
      }));
      layers.push(new TextLayer({
        id: 'mf-agg-summary-labels',
        data: aggNodes,
        pickable: true,
        getPosition: d => d.pos,
        getText: d => d.agg.shortLabel,
        characterSet: 'auto',
        getSize: d => d.agg.iso3 === state.selectedIso ? 11.5 : 10.5,
        getColor: d => d.agg.iso3 === state.selectedIso ? [243, 242, 238, 255] : [40, 43, 41, 255],
        getBackgroundColor: d => d.agg.iso3 === state.selectedIso ? [40, 43, 41, 240] : [243, 242, 238, 232],
        background: true,
        backgroundPadding: [4, 2],
        getPixelOffset: [0, 15],
        fontFamily: 'ui-monospace, SFMono-Regular, Consolas, monospace',
        fontWeight: 700,
        onClick: info => {
          if (info.object?.agg) selectCountry(info.object.agg.iso3);
        },
        updateTriggers: {
          getColor: [state.selectedIso],
          getBackgroundColor: [state.selectedIso],
        },
      }));
    }

    // 5. Dynamic Live What-If Scenario Vector & Target Marker (BIT Graphite + Forge Brass — NEVER static!)
    if (state.oosLive) {
      const { anchorPos, oosPos, iso3, oosRegime } = state.oosLive;
      layers.push(new LineLayer({
        id: 'mf-whatif-vector',
        data: [{ s: anchorPos, t: oosPos }],
        getSourcePosition: d => d.s,
        getTargetPosition: d => d.t,
        getColor: [40, 43, 41, 240],
        getWidth: 3.0,
        widthUnits: 'pixels',
      }));
      layers.push(markerLayer({
        id: 'mf-whatif-marker',
        data: [{ pos: oosPos }],
        getRadius: 10.5,
        getColor: [133, 120, 84, is3D() ? 255 : 245], // Forge Brass #857854
        getLineColor: [40, 43, 41, 255],   // Graphite Deep #282B29
        getLineWidth: 2.8,
      }));
      layers.push(new TextLayer({
        id: 'mf-whatif-label',
        data: [{ pos: oosPos, txt: `★ ${iso3} What-If (G${oosRegime})` }],
        getPosition: d => d.pos,
        getText: d => d.txt,
        characterSet: 'auto',
        getSize: 12,
        getColor: [40, 43, 41, 255],
        getBackgroundColor: [229, 220, 191, 235], // BIT Leaf #E5DCBF pill background
        background: true,
        backgroundPadding: [5, 2],
        getPixelOffset: [0, 17],
        fontFamily: 'Arial, Helvetica, sans-serif',
        fontWeight: 700,
      }));
    }

    return layers;
  }

  function syncDeck(resetView = false) {
    if (deckgl && !resetView) {
      deckgl.setProps({ layers: buildLayers() });
      return;
    }

    const threeD = is3D();
    const stage = q('#mf-deck-stage');
    const stageSize = Math.min(stage.clientWidth, stage.clientHeight) || 420;
    const fitZoom = Math.log2(Math.min(1, stageSize / 420));
    q('#mf-stage-caption').textContent = threeD
      ? 'Drag to rotate · Right-drag to pan · Scroll or pinch to zoom · Select a sphere to inspect'
      : 'Drag to pan · Scroll or pinch to zoom · Select a country marker to inspect';

    const views = threeD
      ? new OrbitView({ id: 'orbit', orbitAxis: 'Z', fovy: 45 })
      : new OrthographicView({ id: 'ortho', controller: true });

    const initialViewState = threeD
      ? { target: [0, 0, 0], rotationX: 25, rotationOrbit: -28, zoom: (state.viewMode === 'mfa3d' ? 1.2 : 1.65) + fitZoom, minZoom: -0.5, maxZoom: 5.5 }
      : { target: [0, 0, 0], zoom: 1.72 + fitZoom, minZoom: -0.5, maxZoom: 6.0 };

    if (!deckgl) {
      deckgl = new Deck({
        parent: stage,
        views,
        initialViewState,
        controller: true,
        effects: [new LightingEffect({
          ambient: new AmbientLight({ intensity: 1.0 }),
          key: new DirectionalLight({ direction: [-1, 2, -2], intensity: 0.95 }),
        })],
        layers: buildLayers(),
        getTooltip: ({ object }) => {
          if (object?.agg) {
            const a = object.agg;
            const yi = Math.min(56, Math.max(0, Math.round(state.currentYear) - 1970));
            return {
              html: `
                <div style="font-size:13px;font-weight:700;color:#ecebe0">${a.country_name} · ${Math.round(state.currentYear)}</div>
                <div style="color:#e5dcbf;margin-top:2px;font-size:12px">${a.m49_region} (${a.n_members} countries)</div>
                <div style="color:#cbcebf;font-size:11.5px;margin-top:4px;line-height:1.4">
                  Avg Measured Data: <b>${(a.covByYr[yi] * 100).toFixed(1)}%</b> (${a.directByYr[yi].toFixed(0)} direct indicators/country)<br/>
                  Avg Uncertainty: <b>${a.sdByYr[yi].toFixed(2)}</b> · Group Shift: <b>${a.stepByYr[yi].toFixed(2)}</b>
                </div>
                <div style="color:#949d82;font-size:11px;margin-top:4px">Click ◆ benchmark to inspect group indicator drivers →</div>
              `,
              style: {
                backgroundColor: '#282b29',
                border: '1px solid #4c514a',
                borderRadius: '8px',
                padding: '9px 11px',
                maxWidth: '320px',
                fontFamily: 'Arial, Helvetica, sans-serif',
              },
            };
          }
          const pt = object?.pt;
          if (!pt) return null;
          const reg = state.manifest.regimes_primary[pt.regime_primary];
          const cleanReg = reg ? reg.label.replace(/^R(\d+):/, 'G$1 ·') : `Group ${pt.regime_primary}`;
          return {
            html: `
              <div style="font-size:13px;font-weight:700;color:#ecebe0">${pt.country_name} (${pt.iso3}) · ${pt.year}</div>
              <div style="color:#e5dcbf;margin-top:2px;font-size:12px">${cleanReg}</div>
              <div style="color:#cbcebf;font-size:11.5px;margin-top:4px;line-height:1.4">
                Measured Data: <b>${(pt.obs_coverage_mfa * 100).toFixed(1)}%</b> (${pt.n_obs_direct} direct indicators across ${pt.domain_coverage_count}/10 topics)<br/>
                Estimate Uncertainty: <b>${pt.latent_posterior_sd.toFixed(2)}</b> · Yearly Shift: <b>${pt.latent_step_norm.toFixed(2)}</b>
              </div>
              <div style="color:#949d82;font-size:11px;margin-top:4px">Select this marker to inspect top indicator drivers →</div>
            `,
            style: {
              backgroundColor: '#282b29',
              border: '1px solid #4c514a',
              borderRadius: '8px',
              padding: '9px 11px',
              maxWidth: '310px',
              fontFamily: 'Arial, Helvetica, sans-serif',
            },
          };
        },
      });
    } else {
      deckgl.setProps({ views, initialViewState, layers: buildLayers() });
    }
  }

  function fmtPhys(v, unit) {
    if (v === null || v === undefined || Number.isNaN(v)) return null;
    const a = Math.abs(v);
    const s = a >= 1e6 ? `${(v / 1e6).toFixed(2)}M` : (a >= 1e3 ? `${(v / 1e3).toFixed(1)}k` : (a >= 10 ? v.toFixed(1) : v.toFixed(2)));
    return unit ? `${s} ${unit}` : s;
  }

  function renderLegend() {
    const el = q('#mf-regime-legend');
    el.innerHTML = state.manifest.regimes_primary.map(r => {
      const rgb = MINERAL_EXPANDED[r.regime_id % 10];
      const isHollow = r.regime_id >= 10;
      const cleanName = r.label.replace(/^R\d+:\s*/, '');
      const exIso = r.exemplar_isos_2025?.[0] || 'CHN';
      const clustKey = `CLUST:G${r.regime_id}`;
      const targetKey = state.aggTrajByKey.has(clustKey) ? clustKey : exIso;
      const growBadge = r.era_type === 'emerging_regime'
        ? '<span class="mf-pill mf-pill-grow" title="Expanded strongly since 1990">Growing</span>'
        : '';
      return `
        <div class="mf-leg-row" data-ex-iso="${targetKey}" title="Click to inspect Group G${r.regime_id} summary path & drivers | 1990: ${r.share_1990_pct}% → 2025: ${r.share_2025_pct}% | Examples: ${(r.exemplar_isos_2025 || []).join(', ')}">
          <span class="mf-swatch ${isHollow ? 'hollow' : ''}" style="background:${rgbCss(rgb)}"></span>
          <span class="mf-leg-code">G${r.regime_id}</span>
          <span class="mf-leg-name">${cleanName}</span>
          ${growBadge}
          <span style="font-family:var(--font-mono);font-size:11px;color:var(--color-muted)">${r.share_2025_pct.toFixed(1)}%</span>
        </div>
      `;
    }).join('');
    el.querySelectorAll('.mf-leg-row').forEach(row => {
      row.addEventListener('click', () => {
        const key = row.getAttribute('data-ex-iso');
        if (key && (state.aggTrajByKey.has(key) || state.trajByIso.has(key))) selectCountry(key);
      });
    });
  }

  function renderInspector() {
    const yrInt = Math.round(state.currentYear);
    const yi = Math.min(56, Math.max(0, yrInt - 1970));
    const aggTraj = state.aggTrajByKey.get(state.selectedIso) || null;
    const traj = aggTraj || state.trajByIso.get(state.selectedIso);
    if (!traj) return;

    const stepYr = Math.max(1971, yrInt);
    let drivers = [];

    if (aggTraj) {
      q('#mf-insp-title').textContent = `${aggTraj.country_name} · ${yrInt}`;
      q('#mf-insp-sub').textContent = `${aggTraj.m49_region} · ${aggTraj.n_members} sovereign countries`;
      q('#mf-kpi-cov').textContent = `${(aggTraj.covByYr[yi] * 100).toFixed(1)}% (~${aggTraj.directByYr[yi].toFixed(0)})`;
      q('#mf-kpi-sd').textContent = aggTraj.sdByYr[yi].toFixed(2);
      q('#mf-kpi-step').textContent = aggTraj.stepByYr[yi].toFixed(2);
      q('#mf-step-hdr').textContent = `What Pushed This Group (${stepYr - 1} → ${stepYr})?`;

      // Compute exact 64D single-year step attribution for Global / Region / Cluster centroid!
      const sYi = stepYr - 1970;
      const bPrev = (sYi - 1) * D, bCurr = sYi * D;
      const dzStep = new Float64Array(D);
      for (let k = 0; k < D; k++) dzStep[k] = aggTraj.zMean[bCurr + k] - aggTraj.zMean[bPrev + k];
      drivers = state.indicators.filter(Boolean).map(ind => {
        let dot = 0;
        for (let k = 0; k < D; k++) dot += dzStep[k] * ind.v[k];
        return {
          col_idx: ind.col_idx,
          dz_dot_vk: dot,
          mfa_score: Math.abs(dot) * Math.sqrt(ind.alpha),
          val_prev: null,
          val_curr: null,
          obs_pair: 0,
        };
      }).sort((a, b) => b.mfa_score - a.mfa_score).slice(0, 5);
    } else {
      const pt = state.pointsByRow[traj.country_idx * 57 + yi];
      if (!pt) return;
      const reg = state.manifest.regimes_primary[pt.regime_primary];
      const cleanReg = reg ? reg.label.replace(/^R(\d+):/, 'G$1 ·') : `G${pt.regime_primary}`;
      q('#mf-insp-title').textContent = `${pt.country_name} (${pt.iso3}) · ${pt.year}`;
      q('#mf-insp-sub').textContent = `${pt.m49_region} · ${pt.income_level} · ${cleanReg}`;

      q('#mf-kpi-cov').textContent = `${(pt.obs_coverage_mfa * 100).toFixed(1)}% (${pt.n_obs_direct})`;
      q('#mf-kpi-sd').textContent = pt.latent_posterior_sd.toFixed(2);
      q('#mf-kpi-step').textContent = pt.latent_step_norm.toFixed(2) + (pt.is_regime_switch_step ? ' ★' : '');

      q('#mf-step-hdr').textContent = `What Pushed This Country (${stepYr - 1} → ${stepYr})?`;
      const slug = state.oosWeights.iso_to_region_slug[state.selectedIso] || 'americas';
      drivers = state.regionDriverCache.get(slug)?.get(state.selectedIso)?.get(stepYr) || [];
    }

    if (drivers.length === 0) {
      q('#mf-step-list').innerHTML = '<div style="color:var(--color-muted);font-size:12px;">Move to 1971 or later to view yearly changes.</div>';
    } else {
      const maxMfa = Math.max(0.05, ...drivers.map(d => Math.abs(d.mfa_score)));
      q('#mf-step-list').innerHTML = drivers.slice(0, 5).map((d, rankIdx) => {
        const ind = state.indicators[d.col_idx] || { name: `Indicator ${d.col_idx}`, unit: '', domain: '' };
        const wPct = Math.min(100, Math.round((Math.abs(d.mfa_score) / maxMfa) * 100));
        const up = d.dz_dot_vk >= 0;
        const barHex = MINERAL_HEX[rankIdx % 10];
        const statusText = (d.obs_pair === 2 && d.val_prev !== null && d.val_curr !== null)
          ? `✓ Measured: ${fmtPhys(d.val_prev, '')} → ${fmtPhys(d.val_curr, ind.unit)}`
          : (aggTraj ? `◆ ${aggTraj.n_members}-country shift` : '◐ Estimated group trend');
        const dbId = ind.ind_key && ind.ind_key.startsWith('DB:') ? ind.ind_key.slice(3) : '';
        const canDrill = Boolean(dbId && window.openBITIndicatorDrawer);
        return `
          <div class="mf-driver-card" ${canDrill ? `data-drill-db="${dbId}" data-drill-yr="${stepYr}" style="cursor:pointer" title="Click to inspect Global, Regional, Cluster & National trajectories for ${ind.name}"` : ''}>
            <div class="mf-driver-top">
              <span class="mf-driver-title" title="${ind.name}">${ind.name}${canDrill ? ' ↗' : ''}</span>
              <span class="mf-driver-num">${up ? '↑ +' : '↓ '}${d.dz_dot_vk.toFixed(2)}</span>
            </div>
            <div class="mf-driver-sub">
              <span>${friendlyDomain(ind.domain)}</span>
              <span style="font-family:var(--font-mono);font-size:10.5px;">${statusText}</span>
            </div>
            <div class="mf-bar-track"><div class="mf-bar-fill" style="width:${wPct}%;background:${barHex}"></div></div>
          </div>
        `;
      }).join('');
      q('#mf-step-list').querySelectorAll('[data-drill-db]').forEach(card => {
        card.addEventListener('click', () => {
          const cid = Number(card.getAttribute('data-drill-db'));
          const yr = Number(card.getAttribute('data-drill-yr'));
          if (window.openBITIndicatorDrawer) window.openBITIndicatorDrawer(cid, state.selectedIso, yr);
        });
      });
    }

    // 2. Client-side exact multi-year shift (winY0 -> winY1) across all 897 indicators in D=64 space!
    const y0 = Math.min(state.winY0, state.winY1 - 1);
    const y1 = Math.max(state.winY1, y0 + 1);
    const dz = new Float64Array(D);
    if (aggTraj) {
      const b0 = (y0 - 1970) * D;
      const b1 = (y1 - 1970) * D;
      for (let k = 0; k < D; k++) dz[k] = aggTraj.zMean[b1 + k] - aggTraj.zMean[b0 + k];
      q('#mf-win-hdr').textContent = `Long-Term Shift (${y0} → ${y1}) · ${aggTraj.shortLabel}`;
    } else {
      const b0 = (traj.country_idx * 57 + (y0 - 1970)) * D;
      const b1 = (traj.country_idx * 57 + (y1 - 1970)) * D;
      for (let k = 0; k < D; k++) dz[k] = state.zLatent[b1 + k] - state.zLatent[b0 + k];
      const r0 = traj.regimes[y0 - 1970];
      const r1 = traj.regimes[y1 - 1970];
      q('#mf-win-hdr').textContent = `Long-Term Shift (${y0} → ${y1}) · G${r0} → G${r1}`;
    }

    const domSum = new Map();
    const domW = new Map();
    const scoredInds = [];
    for (const ind of state.indicators) {
      if (!ind) continue;
      let dot = 0;
      for (let k = 0; k < D; k++) dot += dz[k] * ind.v[k];
      domSum.set(ind.domain, (domSum.get(ind.domain) || 0) + dot * ind.alpha);
      domW.set(ind.domain, (domW.get(ind.domain) || 0) + ind.alpha);

      const vp = !aggTraj ? state.milestonePhys.get(`${traj.country_idx}_${y0}_${ind.col_idx}`) : undefined;
      const vc = !aggTraj ? state.milestonePhys.get(`${traj.country_idx}_${y1}_${ind.col_idx}`) : undefined;
      const hasBoth = (vp !== undefined && vc !== undefined);
      const boost = hasBoth ? 2.2 : 1.0;
      scoredInds.push({
        ind,
        dot,
        score: Math.abs(dot) * Math.sqrt(ind.alpha) * boost,
        vp: vp !== undefined ? vp : null,
        vc: vc !== undefined ? vc : null,
        hasBoth,
      });
    }
    scoredInds.sort((a, b) => b.score - a.score);

    const domRows = Array.from(domSum.keys()).map(dm => ({
      dm,
      val: domSum.get(dm) / Math.max(domW.get(dm), 1e-8),
    })).sort((a, b) => Math.abs(b.val) - Math.abs(a.val)).slice(0, 6);

    const maxDom = Math.max(0.05, ...domRows.map(r => Math.abs(r.val)));
    q('#mf-dom-bars').innerHTML = domRows.map((r, idx) => {
      const w = Math.min(100, Math.round((Math.abs(r.val) / maxDom) * 100));
      const up = r.val >= 0;
      return `
        <div class="mf-dom-row">
          <span class="mf-dom-lbl" title="${friendlyDomain(r.dm)}">${friendlyDomain(r.dm)}</span>
          <div class="mf-dom-track"><div class="mf-bar-fill" style="width:${w}%;background:${MINERAL_HEX[idx % 10]}"></div></div>
          <span class="mf-dom-val">${up ? '↑ +' : '↓ '}${r.val.toFixed(2)}</span>
        </div>
      `;
    }).join('');

    q('#mf-win-drivers').innerHTML = scoredInds.slice(0, 5).map(item => {
      const up = item.dot >= 0;
      const physTxt = item.hasBoth
        ? `✓ ${fmtPhys(item.vp, '')} → ${fmtPhys(item.vc, item.ind.unit)}`
        : (aggTraj ? `◆ ${aggTraj.n_members} countries` : '◐ Estimated trend');
      const dbId = item.ind.ind_key && item.ind.ind_key.startsWith('DB:') ? item.ind.ind_key.slice(3) : '';
      const canDrill = Boolean(dbId && window.openBITIndicatorDrawer);
      return `
        <div ${canDrill ? `data-drill-win="${dbId}" style="display:grid;grid-template-columns:1fr auto auto;gap:6px;align-items:center;padding:4px 2px;border-bottom:1px solid var(--color-line);font-size:11.5px;cursor:pointer;" title="Click to inspect Global, Regional, Cluster & National trajectories"` : `style="display:grid;grid-template-columns:1fr auto auto;gap:6px;align-items:center;padding:4px 0;border-bottom:1px solid var(--color-line);font-size:11.5px;"`}>
          <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${item.ind.name}">${item.ind.name}${canDrill ? ' ↗' : ''}</span>
          <span style="font-family:var(--font-mono);font-size:10.5px;color:var(--color-muted);">${physTxt}</span>
          <span style="font-family:var(--font-mono);">${up ? '↑ +' : '↓ '}${item.dot.toFixed(2)}</span>
        </div>
      `;
    }).join('');
    q('#mf-win-drivers').querySelectorAll('[data-drill-win]').forEach(row => {
      row.addEventListener('click', () => {
        const cid = Number(row.getAttribute('data-drill-win'));
        if (window.openBITIndicatorDrawer) window.openBITIndicatorDrawer(cid, state.selectedIso, y1);
      });
    });
  }

  async function selectCountry(iso3) {
    state.selectedIso = iso3;
    q('#mf-country-select').value = iso3;
    if (!state.aggTrajByKey.has(iso3)) {
      await ensureRegionDriversLoaded(iso3);
    }
    recomputeLiveWhatIf();
    renderInspector();
    syncDeck(false);
  }

  // Populate Country / Scope & What-If Indicator selects
  const cSel = q('#mf-country-select');
  const sortedTraj = [...state.trajectories].sort((a, b) => a.country_name.localeCompare(b.country_name));
  cSel.innerHTML = `
    <optgroup label="Global &amp; UN World Regions">
      <option value="GLOBAL">◆ Global Benchmark (195 countries)</option>
      ${state.aggRegionTrajs.map(a => `<option value="${a.iso3}">◆ ${a.country_name} (${a.n_members})</option>`).join('')}
    </optgroup>
    <optgroup label="Climate &amp; Energy Clusters (2025)">
      ${state.aggClusterTrajs.map(a => `<option value="${a.iso3}">◆ ${a.country_name} (${a.n_members})</option>`).join('')}
    </optgroup>
    <optgroup label="Sovereign Countries (195)">
      ${sortedTraj.map(t => `<option value="${t.iso3}">${t.country_name} (${t.iso3})${t.switched_1990_2025 ? ' ★' : ''}</option>`).join('')}
    </optgroup>
  `;
  cSel.value = state.selectedIso;

  const oosSel = q('#mf-oos-ind');
  const topInds = state.indicators.filter(Boolean).sort((a, b) => b.n_countries - a.n_countries).slice(0, 220);
  oosSel.innerHTML = topInds.map(ind => `<option value="${ind.col_idx}">${ind.name.slice(0, 56)}${ind.unit ? ' (' + ind.unit + ')' : ''}</option>`).join('');

  // Bind UI Controls
  cSel.addEventListener('change', e => selectCountry(e.target.value));

  q('#mf-agg-select').addEventListener('change', e => {
    state.aggOverlayMode = e.target.value;
    syncDeck(false);
  });

  q('#mf-view-select').addEventListener('change', e => {
    state.viewMode = e.target.value;
    recomputeLiveWhatIf();
    syncDeck(true);
  });

  q('#mf-color-select').addEventListener('change', e => {
    state.colorMode = e.target.value;
    syncDeck(false);
  });

  // Update dynamic cluster counts in Color By select
  if (state.manifest?.leiden_resolutions) {
    const lr = state.manifest.leiden_resolutions;
    const optsColor = q('#mf-color-select').options;
    if (optsColor[0] && lr.primary) optsColor[0].textContent = `${lr.primary.n_clusters} Climate & Energy Groups`;
    if (optsColor[1] && lr.coarse) optsColor[1].textContent = `${lr.coarse.n_clusters} Broad Global Groups`;
    if (optsColor[2] && lr.fine) optsColor[2].textContent = `${lr.fine.n_clusters} Detailed Subgroups`;
  }

  q('#mf-era-select').addEventListener('change', async e => {
    const opt = e.target.selectedOptions[0];
    const era = e.target.value;
    const y0 = Number(opt.getAttribute('data-y0') || 1970);
    const y1 = Number(opt.getAttribute('data-y1') || 2026);
    state.eraY0 = y0;
    state.eraY1 = y1;
    // Stream static pre-partitioned .arrow era tile on demand if not yet cached
    if (era !== 'all' && !state.loadedEraTiles.has(era)) {
      await loadArrow(`tiles/points_era_${era}.arrow`);
      state.loadedEraTiles.add(era);
    }
    const slider = q('#mf-year-slider');
    slider.min = String(y0);
    slider.max = String(y1);
    if (state.currentYear < y0 || state.currentYear > y1) {
      state.currentYear = y1;
      slider.value = String(y1);
      q('#mf-year-readout').textContent = String(y1);
    }
    recomputeLiveWhatIf();
    renderInspector();
    syncDeck(false);
  });

  q('#mf-year-slider').addEventListener('input', e => {
    state.currentYear = parseFloat(e.target.value);
    q('#mf-year-readout').textContent = Math.round(state.currentYear);
    recomputeLiveWhatIf(); // Moves What-If marker live with year scrubber!
    renderInspector();
    syncDeck(false);
  });

  function tickPlay(ts) {
    if (!state.playing) return;
    if (!lastTick) lastTick = ts;
    const dt = (ts - lastTick) / 1000.0;
    lastTick = ts;
    state.currentYear += dt * 4.5;
    if (state.currentYear > state.eraY1) state.currentYear = state.eraY0;
    q('#mf-year-slider').value = state.currentYear.toFixed(2);
    q('#mf-year-readout').textContent = Math.round(state.currentYear);
    recomputeLiveWhatIf(); // Moves What-If marker smoothly at 60 FPS during Play!
    renderInspector();
    syncDeck(false);
    animFrame = requestAnimationFrame(tickPlay);
  }

  q('#mf-play-btn').addEventListener('click', e => {
    state.playing = !state.playing;
    e.currentTarget.textContent = state.playing ? '⏸ Pause' : '▶ Play 1970–2026';
    if (state.playing) {
      lastTick = 0;
      animFrame = requestAnimationFrame(tickPlay);
    } else if (animFrame) {
      cancelAnimationFrame(animFrame);
    }
  });

  q('#mf-chk-trails').addEventListener('change', e => {
    state.showTrails = e.target.checked;
    syncDeck(false);
  });

  q('#mf-chk-edges').addEventListener('change', async e => {
    state.showEdges = e.target.checked;
    if (state.showEdges) await ensureEdgesLoaded();
    syncDeck(false);
  });

  q('#mf-chk-switchers').addEventListener('change', e => {
    state.onlySwitchers = e.target.checked;
    syncDeck(false);
  });

  q('#mf-win-y0').addEventListener('change', e => {
    state.winY0 = parseInt(e.target.value, 10);
    renderInspector();
  });

  q('#mf-win-y1').addEventListener('change', e => {
    state.winY1 = parseInt(e.target.value, 10);
    renderInspector();
  });

  // Live What-If Slider & Indicator Selector (real-time 60-FPS updates as you drag!)
  function applySingleSliderScenario() {
    const dz = parseFloat(q('#mf-oos-slider').value);
    const colIdx = parseInt(oosSel.value, 10);
    if (Math.abs(dz) < 0.01) {
      q('#mf-oos-slider-lbl').textContent = '0.0 (No change)';
      state.activePerturbs = [];
    } else {
      const desc = dz > 0 ? `+${dz.toFixed(2)} (Higher)` : `${dz.toFixed(2)} (Lower)`;
      q('#mf-oos-slider-lbl').textContent = desc;
      state.activePerturbs = [{ col_idx: colIdx, delta_z: dz }];
    }
    updateScenarioDeltaVector();
    syncDeck(false);
  }

  q('#mf-oos-slider').addEventListener('input', applySingleSliderScenario);
  oosSel.addEventListener('change', () => {
    if (Math.abs(parseFloat(q('#mf-oos-slider').value)) >= 0.01) applySingleSliderScenario();
  });

  q('#mf-preset-clean').addEventListener('click', () => {
    q('#mf-oos-slider').value = '2.0';
    q('#mf-oos-slider-lbl').textContent = 'Preset: Clean Grid Boom';
    const boost = state.indicators.filter(x => x && /renewable|solar|wind|clean sources/i.test(x.name)).slice(0, 7).map(x => ({ col_idx: x.col_idx, delta_z: 2.2 }));
    const cut = state.indicators.filter(x => x && /coal|fossil|FORGE:2\.5/i.test(x.name + ' ' + x.ind_key)).slice(0, 4).map(x => ({ col_idx: x.col_idx, delta_z: -2.0 }));
    state.activePerturbs = [...boost, ...cut];
    updateScenarioDeltaVector();
    syncDeck(false);
  });

  q('#mf-preset-buildings').addEventListener('click', () => {
    q('#mf-oos-slider').value = '2.0';
    q('#mf-oos-slider-lbl').textContent = 'Preset: Net-Zero Buildings';
    const boost = state.indicators.filter(x => x && /FORGE:1\.5|FORGE:1\.7|FORGE:8\.1|FORGE:8\.2|FORGE:7\.1|renovation|building energy/i.test(x.name + ' ' + x.ind_key)).slice(0, 7).map(x => ({ col_idx: x.col_idx, delta_z: 2.3 }));
    const cut = state.indicators.filter(x => x && /FORGE:2\.4|FORGE:2\.5|buildings sector greenhouse/i.test(x.name + ' ' + x.ind_key)).slice(0, 3).map(x => ({ col_idx: x.col_idx, delta_z: -1.8 }));
    state.activePerturbs = [...boost, ...cut];
    updateScenarioDeltaVector();
    syncDeck(false);
  });

  q('#mf-preset-clear').addEventListener('click', () => {
    q('#mf-oos-slider').value = '0';
    q('#mf-oos-slider-lbl').textContent = '0.0 (No change)';
    state.activePerturbs = [];
    updateScenarioDeltaVector();
    syncDeck(false);
  });

  renderLegend();
  syncDeck(true);
  await selectCountry(opts.initialIso || 'CAN');
  return { selectCountry, setYear: yr => { state.currentYear = yr; recomputeLiveWhatIf(); syncDeck(false); } };
}

window.mountBITManifoldExplorer = mountBITManifoldExplorer;

// Auto-mount if standalone container is present on the page
const standaloneEl = document.getElementById('manifold-standalone-root');
if (standaloneEl) {
  mountBITManifoldExplorer(standaloneEl, { baseUrl: '.', initialIso: 'CAN' }).catch(err => {
    console.error('Failed mounting BIT Manifold Explorer:', err);
  });
}
