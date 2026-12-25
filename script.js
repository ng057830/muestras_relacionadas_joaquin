/* =========================================================================
   MUESTRAS RELACIONADAS (APAREADAS) · GESTIÓN DEL ESTRÉS (JOAQUÍN · 2026-12-25)
   Población N = 50 000 participantes · D_i = X_i - Y_i · Distribución t de Student
   ========================================================================= */

const POP_SIZE = 50000;

const CLASS_DEFAULT_ROWS = [
  { d: -1, f: 3, desc: 'Estrés aumentó' },
  { d: 0,  f: 6, desc: 'Sin cambio' },
  { d: 1,  f: 6, desc: 'Estrés disminuyó' },
  { d: 2,  f: 6, desc: 'Estrés disminuyó' },
  { d: 3,  f: 6, desc: 'Estrés disminuyó' },
  { d: 4,  f: 3, desc: 'Estrés disminuyó' }
];

const state = {
  popX: new Float32Array(POP_SIZE),
  popY: new Float32Array(POP_SIZE),
  popD: new Float32Array(POP_SIZE),
  meanXReal: 0,
  meanYReal: 0,
  muDReal: 0,
  sdDReal: 0,
  muDUnlocked: false,
  scenario: 'effective',

  confLevel: 0.95,
  tailType: 'right', // 'two' | 'right' | 'left'
  n: 30,

  currentSample: null,
  experiments: [],
  selectedExpId: null,

  // Vista 2 (Distribución t)
  tAlpha: 0.05,
  tTail: 'right',
  tDf: 29,
  showNormalOnT: false,
  showSampleOnT: true,

  // Vista 4 (Ejercicio de clase editable)
  classRows: CLASS_DEFAULT_ROWS.map((r) => ({ ...r })),

  seedCounter: 1,
  batchTimer: null
};

/* =========================================================
   UTILIDADES MATEMÁTICAS: GAMMA, BETA INCOMPLETA, t DE STUDENT Y NORMAL
   ========================================================= */

function mulberry32(a) {
  return function () {
    let t = (a += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function normalPDF(x) {
  return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
}

function logGamma(z) {
  const g = 7;
  const p = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = p[0];
  for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a, b, x) {
  const MAXIT = 200;
  const EPS = 3e-12;
  const FPMIN = 1e-30;
  const qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

function regIncBeta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2)) return (bt * betacf(a, b, x)) / a;
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

function tPDF(x, df) {
  const logC = logGamma((df + 1) / 2) - logGamma(df / 2) - 0.5 * Math.log(df * Math.PI);
  return Math.exp(logC - ((df + 1) / 2) * Math.log(1 + (x * x) / df));
}

function tCDF(x, df) {
  if (x === 0) return 0.5;
  const z = df / (df + x * x);
  const ib = regIncBeta(z, df / 2, 0.5);
  return x > 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

function tInv(p, df) {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return 0;
  if (p < 0.5) return -tInv(1 - p, df);
  let lo = 0, hi = 1;
  while (tCDF(hi, df) < p && hi < 1e5) hi *= 2;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (tCDF(mid, df) < p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function fmt(num, dec = 2) {
  if (!Number.isFinite(num)) return num > 0 ? '+∞' : '−∞';
  return Number(num).toFixed(dec).replace('.', ',');
}

function fmtSigned(num, dec = 2) {
  if (!Number.isFinite(num)) return num > 0 ? '+∞' : '−∞';
  const sign = num > 0 ? '+' : '';
  return `${sign}${fmt(num, dec)}`;
}

function fmtPval(p) {
  if (p < 0.0001) return '< 0,0001';
  return fmt(p, 4);
}

function renderTexInto(el, tex, displayMode = false) {
  if (!el) return;
  if (window.katex) {
    window.katex.render(tex, el, { throwOnError: false, displayMode });
  } else {
    el.textContent = tex;
  }
}

function renderAllMath() {
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true }
      ],
      throwOnError: false
    });
  }
}

/* =========================================================
   POBLACIÓN PAREADA (N = 50 000 PARTICIPANTES ANTES / DESPUÉS)
   ========================================================= */

function generatePopulation(isInitial = false) {
  let rng, targetMuD, targetSdD;
  if (isInitial) {
    rng = mulberry32(20261225);
    targetMuD = 1.50;
    targetSdD = 1.52;
  } else {
    state.seedCounter++;
    rng = mulberry32(Date.now() + state.seedCounter * 9973);
    if (state.scenario === 'null') {
      targetMuD = 0.0;
      targetSdD = 1.45 + rng() * 0.35;
    } else if (state.scenario === 'effective') {
      targetMuD = 1.15 + rng() * 0.70;
      targetSdD = 1.35 + rng() * 0.40;
    } else {
      targetMuD = -1.2 + rng() * 3.0;
      targetSdD = 1.2 + rng() * 0.65;
    }
  }

  let sumX = 0, sumY = 0, sumD = 0;
  for (let i = 0; i < POP_SIZE; i++) {
    // Estrés inicial X en escala ~[0, 20], Y = X - D
    const x = Math.max(2, Math.min(20, 12.0 + 2.6 * randNormal(rng)));
    const d = targetMuD + targetSdD * randNormal(rng);
    const y = Math.max(0, Math.min(20, x - d));
    const dReal = x - y;
    state.popX[i] = x;
    state.popY[i] = y;
    state.popD[i] = dReal;
    sumX += x;
    sumY += y;
    sumD += dReal;
  }

  state.meanXReal = sumX / POP_SIZE;
  state.meanYReal = sumY / POP_SIZE;
  state.muDReal = sumD / POP_SIZE;
  let ssD = 0;
  for (let i = 0; i < POP_SIZE; i++) {
    const diff = state.popD[i] - state.muDReal;
    ssD += diff * diff;
  }
  state.sdDReal = Math.sqrt(ssD / POP_SIZE);

  state.muDUnlocked = false;
  state.currentSample = null;
  state.experiments = [];
  state.selectedExpId = null;
}

/* =========================================================
   MUESTREO Y CÁLCULO DE ESTADÍSTICO t E INTERVALO DE CONFIANZA
   ========================================================= */

function drawPairedSample() {
  const chosen = new Set();
  while (chosen.size < state.n) chosen.add(Math.floor(Math.random() * POP_SIZE));
  const pairs = Array.from(chosen).map((idx) => {
    const x = Math.round(state.popX[idx] * 10) / 10;
    const y = Math.round(state.popY[idx] * 10) / 10;
    const d = Math.round((x - y) * 10) / 10;
    return { id: `P-${String(idx + 1).padStart(5, '0')}`, x, y, d };
  });
  const calc = computePairedStats(pairs, state.confLevel, state.tailType);
  return {
    expNumber: null,
    verified: false,
    hit: null,
    pairs,
    ...calc
  };
}

function computePairedStats(pairs, confLevel, tailType = 'right') {
  const n = pairs.length;
  const df = n - 1;
  let sumX = 0, sumY = 0, sumD = 0, sumD2 = 0;
  let posCount = 0, zeroCount = 0, negCount = 0;
  for (let i = 0; i < n; i++) {
    const p = pairs[i];
    sumX += p.x;
    sumY += p.y;
    sumD += p.d;
    sumD2 += p.d * p.d;
    if (p.d > 0) posCount++;
    else if (p.d < 0) negCount++;
    else zeroCount++;
  }

  const meanX = sumX / n;
  const meanY = sumY / n;
  const meanD = sumD / n;
  const varD = Math.max(1e-9, (sumD2 - n * meanD * meanD) / df);
  const sdD = Math.sqrt(varD);
  const se = sdD / Math.sqrt(n);
  const alpha = 1 - confLevel;
  const tObs = meanD / se;

  let tCrit = 0;
  let ciLow = -Infinity;
  let ciHigh = Infinity;
  let pValue = 1;
  let rejectH0 = false;

  if (tailType === 'two') {
    tCrit = tInv(1 - alpha / 2, df);
    const margin = tCrit * se;
    ciLow = meanD - margin;
    ciHigh = meanD + margin;
    pValue = 2 * (1 - tCDF(Math.abs(tObs), df));
    rejectH0 = Math.abs(tObs) > tCrit;
  } else if (tailType === 'right') {
    tCrit = tInv(1 - alpha, df);
    const margin = tCrit * se;
    ciLow = meanD - margin;
    ciHigh = Infinity;
    pValue = 1 - tCDF(tObs, df);
    rejectH0 = tObs > tCrit;
  } else {
    tCrit = tInv(1 - alpha, df);
    const margin = tCrit * se;
    ciLow = -Infinity;
    ciHigh = meanD + margin;
    pValue = tCDF(tObs, df);
    rejectH0 = tObs < -tCrit;
  }

  // También guardamos el IC bilateral clásico para la lectura estándar
  const tBi = tInv(1 - alpha / 2, df);
  const biLow = meanD - tBi * se;
  const biHigh = meanD + tBi * se;

  return {
    n, df, sumD, sumD2, meanX, meanY, meanD, varD, sdD, se,
    posCount, zeroCount, negCount,
    confLevel, alpha, tailType,
    tObs, tCrit, ciLow, ciHigh, biLow, biHigh, pValue, rejectH0
  };
}

function verifySampleObj(sample) {
  state.muDUnlocked = true;
  sample.verified = true;
  sample.hit = state.muDReal >= sample.ciLow && state.muDReal <= sample.ciHigh ? 1 : 0;
  sample.expNumber = state.experiments.length + 1;
  state.experiments.push(sample);
  state.selectedExpId = sample.expNumber;
}

function recalculateAll() {
  if (state.currentSample && !state.currentSample.verified) {
    Object.assign(
      state.currentSample,
      computePairedStats(state.currentSample.pairs, state.confLevel, state.tailType)
    );
  }
  state.experiments.forEach((exp) => {
    Object.assign(exp, computePairedStats(exp.pairs, state.confLevel, state.tailType));
    exp.hit = state.muDReal >= exp.ciLow && state.muDReal <= exp.ciHigh ? 1 : 0;
  });
  if (state.selectedExpId !== null) {
    const found = state.experiments.find((e) => e.expNumber === state.selectedExpId);
    if (found) state.currentSample = found;
  }
}

/* =========================================================
   ACTUALIZACIÓN DE TODAS LAS VISTAS
   ========================================================= */

function updateAllViews() {
  updateScoreboard();
  updateControlsState();
  renderCurrentIntervalSVG();
  updateSampleStatsStrip();
  renderPairedLinesSVG();
  renderPairsGrid();
  renderHistorySVG();
  renderTDistSVG();
  renderThreeCasesSVG();
  renderClassExView();
  renderPopulationSVG();
}

function updateScoreboard() {
  const total = state.experiments.length;
  const hits = state.experiments.reduce((acc, e) => acc + e.hit, 0);
  const misses = total - hits;
  const rejects = state.experiments.reduce((acc, e) => acc + (e.rejectH0 ? 1 : 0), 0);

  const confPct = Math.round(state.confLevel * 100);
  document.getElementById('kpi-target-label').textContent = `Confianza: ${confPct} %`;
  document.getElementById('kpi-target-tick').style.left = `${confPct}%`;
  document.getElementById('kpi-ratio').textContent = `${hits} / ${total}`;
  document.getElementById('kpi-misses').textContent = `Fuera (0): ${misses}`;
  document.getElementById('history-reject-summary').textContent =
    `Rechazos de H₀: ${rejects} / ${total}${total ? ` (${fmt((rejects / total) * 100, 1)} %)` : ''}`;

  const hitsDetailEl = document.getElementById('kpi-hits-detail');
  const pctEl = document.getElementById('kpi-pct');
  const barFill = document.getElementById('kpi-bar-fill');

  if (total === 0) {
    hitsDetailEl.textContent = 'Sin muestras';
    pctEl.textContent = '— %';
    barFill.style.width = '0%';
  } else {
    const pct = (hits / total) * 100;
    hitsDetailEl.textContent = `${hits} en 1 · ${misses} en 0`;
    pctEl.textContent = `${fmt(pct, 1)} %`;
    barFill.style.width = `${Math.min(100, pct)}%`;
  }

  const card = document.getElementById('mud-status-card');
  const mudEl = document.getElementById('kpi-mud');
  const mudSub = document.getElementById('kpi-mud-sub');
  const popBadge = document.getElementById('pop-mud-badge');

  if (!state.muDUnlocked) {
    card.classList.remove('unlocked');
    mudEl.textContent = '🔒 Oculta';
    mudSub.textContent = state.currentSample ? 'Pulsa «2. Verificar»' : 'Extrae una muestra primero';
    popBadge.textContent = 'μD real: 🔒 Oculta';
  } else {
    card.classList.add('unlocked');
    mudEl.textContent = `${fmtSigned(state.muDReal, 2)} pts`;
    mudSub.textContent = `σD = ${fmt(state.sdDReal, 2)} · μX = ${fmt(state.meanXReal, 1)}, μY = ${fmt(state.meanYReal, 1)}`;
    popBadge.textContent = `μD real = ${fmtSigned(state.muDReal, 2)} (σD = ${fmt(state.sdDReal, 2)})`;
  }
}

function updateControlsState() {
  const drawBtn = document.getElementById('btn-draw');
  const verifyBtn = document.getElementById('btn-verify');

  drawBtn.textContent = `🧠 1. Evaluar muestra (n = ${state.n})`;
  const canVerify = Boolean(state.currentSample && !state.currentSample.verified);
  verifyBtn.disabled = !canVerify;
  verifyBtn.classList.toggle('pulse', canVerify);
}

/* =========================================================
   SVG HELPER
   ========================================================= */

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== null) el.textContent = text;
  return el;
}

/* =========================================================
   SVG 1: INTERVALO DE CONFIANZA ACTUAL PARA μD
   ========================================================= */

function renderCurrentIntervalSVG() {
  const svg = document.getElementById('svg-current-ci');
  svg.innerHTML = '';

  const W = 860, H = 215;
  const padL = 56, padR = 44, axisY = 160, barY = 96;
  const s = state.currentSample;

  let minV = -2.0, maxV = 3.5;
  if (s) {
    const loRef = Number.isFinite(s.ciLow) ? s.ciLow : s.meanD - 1.5;
    const hiRef = Number.isFinite(s.ciHigh) ? s.ciHigh : s.meanD + 1.5;
    const muRef = state.muDUnlocked ? state.muDReal : 0;
    minV = Math.floor(Math.min(-1, loRef, s.meanD, muRef) * 2 - 1) / 2;
    maxV = Math.ceil(Math.max(2.5, hiRef, s.meanD, muRef) * 2 + 1) / 2;
  }

  const toX = (v) => padL + ((Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * (W - padL - padR);

  // Eje X
  svg.appendChild(svgEl('line', { x1: padL, y1: axisY, x2: W - padR, y2: axisY, stroke: '#94A3B8', 'stroke-width': 1.5 }));
  const span = maxV - minV;
  const step = span <= 4 ? 0.5 : span <= 8 ? 1 : 2;
  for (let v = Math.ceil(minV / step) * step; v <= maxV + 1e-6; v += step) {
    const x = toX(v);
    svg.appendChild(svgEl('line', { x1: x, y1: axisY - 4, x2: x, y2: axisY + 5, stroke: '#94A3B8', 'stroke-width': 1.2 }));
    svg.appendChild(svgEl('text', {
      x, y: axisY + 21, 'text-anchor': 'middle', fill: '#64748B', 'font-size': 11.5, 'font-weight': Math.abs(v) < 1e-6 ? 800 : 600
    }, fmt(v, v % 1 === 0 ? 0 : 1)));
  }

  svg.appendChild(svgEl('text', {
    x: W / 2, y: H - 8, 'text-anchor': 'middle', fill: '#475569', 'font-size': 12, 'font-weight': 700
  }, 'Media de diferencias  μD = μX − μY   (D > 0 indica disminución del estrés)'));

  // Línea de referencia en 0
  const x0 = toX(0);
  svg.appendChild(svgEl('line', { x1: x0, y1: 24, x2: x0, y2: axisY, stroke: '#64748B', 'stroke-width': 1.6, 'stroke-dasharray': '5 4' }));
  svg.appendChild(svgEl('rect', { x: x0 - 48, y: 8, width: 96, height: 20, rx: 10, fill: '#F1F5F9', stroke: '#CBD5E1' }));
  svg.appendChild(svgEl('text', { x: x0, y: 21.5, 'text-anchor': 'middle', fill: '#334155', 'font-size': 11, 'font-weight': 800 }, '0 (sin cambio)'));

  // Línea real μD si está desbloqueada
  if (state.muDUnlocked) {
    const xMu = toX(state.muDReal);
    svg.appendChild(svgEl('line', { x1: xMu, y1: 32, x2: xMu, y2: axisY, stroke: '#0D9488', 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('rect', { x: xMu - 52, y: 31, width: 104, height: 20, rx: 10, fill: '#E6F7F5', stroke: '#0D9488' }));
    svg.appendChild(svgEl('text', { x: xMu, y: 44.5, 'text-anchor': 'middle', fill: '#0F766E', 'font-size': 11, 'font-weight': 800 }, `μD real = ${fmtSigned(state.muDReal, 2)}`));
  }

  if (!s) {
    svg.appendChild(svgEl('text', {
      x: W / 2, y: barY + 4, 'text-anchor': 'middle', fill: '#94A3B8', 'font-size': 14.5, 'font-weight': 700
    }, 'Pulsa «1. Evaluar muestra» para calcular D̄ y el intervalo de confianza'));
    return;
  }

  const color = !s.verified ? '#1E40AF' : s.hit === 1 ? '#059669' : '#DC2626';
  const fillBg = !s.verified ? 'rgba(30,64,175,0.12)' : s.hit === 1 ? 'rgba(5,150,105,0.14)' : 'rgba(220,38,38,0.14)';

  const xL = Number.isFinite(s.ciLow) ? toX(s.ciLow) : padL;
  const xU = Number.isFinite(s.ciHigh) ? toX(s.ciHigh) : W - padR;
  const xMean = toX(s.meanD);

  svg.appendChild(svgEl('rect', { x: xL, y: barY - 14, width: Math.max(4, xU - xL), height: 28, rx: 8, fill: fillBg }));
  svg.appendChild(svgEl('line', { x1: xL, y1: barY, x2: xU, y2: barY, stroke: color, 'stroke-width': 4.5, 'stroke-linecap': 'round' }));

  if (Number.isFinite(s.ciLow)) {
    svg.appendChild(svgEl('line', { x1: xL, y1: barY - 11, x2: xL, y2: barY + 11, stroke: color, 'stroke-width': 3 }));
    svg.appendChild(svgEl('text', { x: xL, y: barY + 28, 'text-anchor': 'middle', fill: color, 'font-size': 11.5, 'font-weight': 800 }, fmt(s.ciLow, 3)));
  } else {
    svg.appendChild(svgEl('polygon', { points: `${xL},${barY} ${xL + 10},${barY - 6} ${xL + 10},${barY + 6}`, fill: color }));
    svg.appendChild(svgEl('text', { x: xL + 4, y: barY + 28, 'text-anchor': 'start', fill: color, 'font-size': 11.5, 'font-weight': 800 }, '−∞'));
  }

  if (Number.isFinite(s.ciHigh)) {
    svg.appendChild(svgEl('line', { x1: xU, y1: barY - 11, x2: xU, y2: barY + 11, stroke: color, 'stroke-width': 3 }));
    svg.appendChild(svgEl('text', { x: xU, y: barY + 28, 'text-anchor': 'middle', fill: color, 'font-size': 11.5, 'font-weight': 800 }, fmt(s.ciHigh, 3)));
  } else {
    svg.appendChild(svgEl('polygon', { points: `${xU},${barY} ${xU - 10},${barY - 6} ${xU - 10},${barY + 6}`, fill: color }));
    svg.appendChild(svgEl('text', { x: xU - 4, y: barY + 28, 'text-anchor': 'end', fill: color, 'font-size': 11.5, 'font-weight': 800 }, '+∞'));
  }

  svg.appendChild(svgEl('circle', { cx: xMean, cy: barY, r: 7, fill: '#6D28D9', stroke: '#FFFFFF', 'stroke-width': 2.2 }));
  svg.appendChild(svgEl('text', { x: xMean, y: barY - 20, 'text-anchor': 'middle', fill: '#6D28D9', 'font-size': 12, 'font-weight': 800 }, `D̄ = ${fmtSigned(s.meanD, 2)}`));
}

/* =========================================================
   ESTADÍSTICOS, CONCLUSIONES Y FÓRMULAS KATEX
   ========================================================= */

function updateSampleStatsStrip() {
  const s = state.currentSample;
  const titleEl = document.getElementById('current-sample-title');
  const statusEl = document.getElementById('current-sample-status');
  const testBadge = document.getElementById('test-badge');
  const verdictBadge = document.getElementById('verdict-badge');
  const cBox = document.getElementById('conclusion-box');
  const cText = document.getElementById('conclusion-text');

  const fLabel = document.getElementById('formula-interval-label');
  const fMath = document.getElementById('formula-interval-math');
  if (state.tailType === 'two') {
    fLabel.textContent = '3. Intervalo de confianza (Bilateral)';
    renderTexInto(fMath, 'IC_{1-\\alpha} = \\bar{D} \\pm t_{1-\\alpha/2;\\,n-1}\\cdot\\frac{S_D}{\\sqrt{n}}', true);
  } else if (state.tailType === 'right') {
    fLabel.textContent = '3. Límite inferior unilateral (Cola derecha)';
    renderTexInto(fMath, '\\left[\\bar{D} - t_{1-\\alpha;\\,n-1}\\cdot\\frac{S_D}{\\sqrt{n}},\\; +\\infty\\right)', true);
  } else {
    fLabel.textContent = '3. Límite superior unilateral (Cola izquierda)';
    renderTexInto(fMath, '\\left(-\\infty,\\; \\bar{D} + t_{1-\\alpha;\\,n-1}\\cdot\\frac{S_D}{\\sqrt{n}}\\right]', true);
  }

  if (!s) {
    titleEl.textContent = 'Ficha de la Muestra Apareada (Dᵢ = Xᵢ − Yᵢ)';
    statusEl.textContent = 'Extrae una muestra de participantes antes y después del programa para estimar μD y contrastar H₀.';
    testBadge.classList.add('hidden');
    verdictBadge.classList.add('hidden');
    cBox.className = 'conclusion-box';
    cText.innerHTML = 'Aún no se ha evaluado ninguna muestra. Pulsa <strong>«1. Evaluar muestra»</strong> para medir el estrés antes (Xᵢ) y después (Yᵢ) y calcular Dᵢ = Xᵢ − Yᵢ.';
    ['st-mx', 'st-my', 'st-md', 'st-sd', 'st-tobs', 'st-ci'].forEach((id) => {
      document.getElementById(id).textContent = '—';
    });
    document.getElementById('formula-substituted-text').textContent = 'Extrae una muestra para ver la sustitución numérica exacta.';
    return;
  }

  titleEl.textContent = s.expNumber
    ? `Muestra #${s.expNumber} (n = ${s.n} participantes · gl = ${s.df})`
    : `Muestra en curso (n = ${s.n} · gl = ${s.df}) — Pendiente de verificar`;
  statusEl.textContent = `Bajó estrés (D>0): ${s.posCount} · Igual (D=0): ${s.zeroCount} · Subió (D<0): ${s.negCount} · Nivel α = ${fmt(s.alpha * 100, 0)} %.`;

  document.getElementById('st-mx').textContent = fmt(s.meanX, 2);
  document.getElementById('st-my').textContent = fmt(s.meanY, 2);
  document.getElementById('st-md').textContent = fmtSigned(s.meanD, 3);
  document.getElementById('st-sd').textContent = `${fmt(s.sdD, 2)} · ${fmt(s.se, 3)}`;
  document.getElementById('st-tobs').textContent = `${fmt(s.tObs, 2)} (p=${fmtPval(s.pValue)})`;

  const ciStr = s.tailType === 'two'
    ? `[${fmt(s.ciLow, 3)}, ${fmt(s.ciHigh, 3)}]`
    : s.tailType === 'right'
      ? `[${fmt(s.ciLow, 3)}, +∞)`
      : `(−∞, ${fmt(s.ciHigh, 3)}]`;
  document.getElementById('st-ci').textContent = ciStr;

  testBadge.classList.remove('hidden');
  if (s.rejectH0) {
    testBadge.className = 'tie-pill tie-rej';
    testBadge.textContent = `Rechaza H₀ (p = ${fmtPval(s.pValue)})`;
  } else {
    testBadge.className = 'tie-pill tie-yes';
    testBadge.textContent = `No rechaza H₀ (p = ${fmtPval(s.pValue)})`;
  }

  verdictBadge.classList.remove('hidden');
  if (!s.verified) {
    verdictBadge.className = 'verdict-badge verdict-pending';
    verdictBadge.textContent = '🔒 Pendiente de verificar';
    cBox.className = 'conclusion-box';
  } else if (s.hit === 1) {
    verdictBadge.className = 'verdict-badge verdict-hit';
    verdictBadge.textContent = '✓ 1 · Acierto (μD dentro)';
    cBox.className = 'conclusion-box is-hit';
  } else {
    verdictBadge.className = 'verdict-badge verdict-miss';
    verdictBadge.textContent = '✕ 0 · Fuera (μD fuera)';
    cBox.className = 'conclusion-box is-miss';
  }

  const decisionMsg = s.rejectH0
    ? `Con α = ${fmt(s.alpha * 100, 0)} % <strong>rechazamos H₀</strong> (t_obs = ${fmt(s.tObs, 3)}, p = ${fmtPval(s.pValue)}): el 0 queda fuera del intervalo ${ciStr}, indicando una diferencia significativa entre las mediciones antes y después.`
    : `Con α = ${fmt(s.alpha * 100, 0)} % <strong>no rechazamos H₀</strong> (t_obs = ${fmt(s.tObs, 3)}, p = ${fmtPval(s.pValue)}): el intervalo ${ciStr} contiene al 0, por lo que no hay evidencia suficiente de cambio poblacional.`;

  const verifyMsg = s.verified
    ? ` Al revelar la población, <strong>μD real = ${fmtSigned(state.muDReal, 2)}</strong> (${s.hit === 1 ? 'dentro del IC ✓' : 'fuera del IC ✕'}).`
    : ' Pulsa <strong>«2. Verificar μD real»</strong> para comparar contra toda la población.';

  cText.innerHTML = decisionMsg + verifyMsg;

  const subEl = document.getElementById('formula-substituted-text');
  const tex = `\\bar{D}=${fmt(s.meanD, 3)},\\; S_D=${fmt(s.sdD, 3)},\\; SE=\\frac{${fmt(s.sdD, 3)}}{\\sqrt{${s.n}}}=${fmt(s.se, 4)} \\;\\Rightarrow\\; t_{\\text{obs}}=\\frac{${fmt(s.meanD, 3)}}{${fmt(s.se, 4)}}=${fmt(s.tObs, 3)}\\;\\;(t_{\\text{crit}}=${fmt(s.tCrit, 4)})`;
  renderTexInto(subEl, tex, false);
}

/* =========================================================
   MINI GRÁFICO DE LÍNEAS APAREADAS (ANTES X_i -> DESPUÉS Y_i)
   ========================================================= */

function renderPairedLinesSVG() {
  const svg = document.getElementById('svg-paired-lines');
  svg.innerHTML = '';
  const W = 520, H = 132, padL = 70, padR = 70, topY = 24, botY = 110;

  svg.appendChild(svgEl('text', { x: padL, y: 15, 'text-anchor': 'middle', fill: '#1E3A8A', 'font-size': 11, 'font-weight': 800 }, 'Antes (Xᵢ)'));
  svg.appendChild(svgEl('text', { x: W - padR, y: 15, 'text-anchor': 'middle', fill: '#0F766E', 'font-size': 11, 'font-weight': 800 }, 'Después (Yᵢ)'));
  svg.appendChild(svgEl('line', { x1: padL, y1: topY, x2: padL, y2: botY, stroke: '#CBD5E1', 'stroke-width': 1.5 }));
  svg.appendChild(svgEl('line', { x1: W - padR, y1: topY, x2: W - padR, y2: botY, stroke: '#CBD5E1', 'stroke-width': 1.5 }));

  const s = state.currentSample;
  if (!s) {
    svg.appendChild(svgEl('text', { x: W / 2, y: 72, 'text-anchor': 'middle', fill: '#94A3B8', 'font-size': 12, 'font-weight': 600 }, 'Aquí verás cómo cambia cada participante antes → después'));
    return;
  }

  let lo = 20, hi = 0;
  s.pairs.forEach((p) => {
    lo = Math.min(lo, p.x, p.y);
    hi = Math.max(hi, p.x, p.y);
  });
  lo = Math.floor(lo) - 0.5;
  hi = Math.ceil(hi) + 0.5;
  const toY = (v) => botY - ((v - lo) / Math.max(1, hi - lo)) * (botY - topY);

  const maxShow = Math.min(s.pairs.length, 45);
  for (let i = 0; i < maxShow; i++) {
    const p = s.pairs[i];
    const col = p.d > 0 ? 'rgba(5,150,105,0.45)' : p.d < 0 ? 'rgba(220,38,38,0.45)' : 'rgba(100,116,139,0.4)';
    svg.appendChild(svgEl('line', { x1: padL, y1: toY(p.x), x2: W - padR, y2: toY(p.y), stroke: col, 'stroke-width': 1.4 }));
  }

  // Línea media destacada
  svg.appendChild(svgEl('line', { x1: padL, y1: toY(s.meanX), x2: W - padR, y2: toY(s.meanY), stroke: '#6D28D9', 'stroke-width': 3.2 }));
  svg.appendChild(svgEl('circle', { cx: padL, cy: toY(s.meanX), r: 5, fill: '#1E40AF', stroke: '#FFF', 'stroke-width': 1.5 }));
  svg.appendChild(svgEl('circle', { cx: W - padR, cy: toY(s.meanY), r: 5, fill: '#0D9488', stroke: '#FFF', 'stroke-width': 1.5 }));

  svg.appendChild(svgEl('text', { x: padL - 10, y: toY(s.meanX) + 4, 'text-anchor': 'end', fill: '#1E3A8A', 'font-size': 11, 'font-weight': 800 }, `X̄=${fmt(s.meanX, 1)}`));
  svg.appendChild(svgEl('text', { x: W - padR + 10, y: toY(s.meanY) + 4, 'text-anchor': 'start', fill: '#0F766E', 'font-size': 11, 'font-weight': 800 }, `Ȳ=${fmt(s.meanY, 1)}`));
  svg.appendChild(svgEl('text', { x: W / 2, y: H - 6, 'text-anchor': 'middle', fill: '#6D28D9', 'font-size': 11, 'font-weight': 800 }, `Cambio medio: D̄ = X̄ − Ȳ = ${fmtSigned(s.meanD, 2)} pts`));
}

/* =========================================================
   TARJETAS DE PARTICIPANTES APAREADOS
   ========================================================= */

function renderPairsGrid() {
  const grid = document.getElementById('pairs-grid');
  const pill = document.getElementById('pairs-tally-pill');
  const s = state.currentSample;

  if (!s) {
    grid.innerHTML = '<div class="empty-state">Sin participantes evaluados aún</div>';
    pill.textContent = 'Bajó / Igual / Subió';
    return;
  }

  pill.textContent = `↓ ${s.posCount} · = ${s.zeroCount} · ↑ ${s.negCount}`;
  const cap = 48;
  const shown = s.pairs.slice(0, cap);
  const html = shown.map((p) => {
    const cls = p.d > 0 ? 'pos' : p.d < 0 ? 'neg' : 'zero';
    return `
      <div class="pair-chip ${cls}">
        <div class="pair-top">
          <span>${p.id}</span>
          <span class="pair-diff">D=${fmtSigned(p.d, 1)}</span>
        </div>
        <div class="pair-xy">${fmt(p.x, 1)} → ${fmt(p.y, 1)}</div>
      </div>
    `;
  }).join('');
  const extra = s.pairs.length > cap
    ? `<div class="voters-overflow-note">… y ${s.pairs.length - cap} participantes más</div>`
    : '';
  grid.innerHTML = html + extra;
}

/* =========================================================
   HISTORIAL DE MUESTRAS (CLICABLE)
   ========================================================= */

function renderHistorySVG() {
  const svg = document.getElementById('svg-history');
  svg.innerHTML = '';

  const exps = state.experiments;
  const W = 500, padL = 44, padR = 22, topPad = 24, rowH = 22;

  if (exps.length === 0) {
    svg.setAttribute('viewBox', `0 0 ${W} 190`);
    svg.appendChild(svgEl('text', { x: W / 2, y: 96, 'text-anchor': 'middle', fill: '#94A3B8', 'font-size': 13, 'font-weight': 600 }, 'Las muestras verificadas aparecerán aquí (1 = acierto, 0 = fuera)'));
    return;
  }

  const H = Math.max(190, topPad + exps.length * rowH + 26);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  let minV = Math.min(-1, state.muDReal - 1.5);
  let maxV = Math.max(2.5, state.muDReal + 1.5);
  exps.forEach((e) => {
    if (Number.isFinite(e.ciLow)) minV = Math.min(minV, e.ciLow);
    if (Number.isFinite(e.ciHigh)) maxV = Math.max(maxV, e.ciHigh);
    minV = Math.min(minV, e.meanD - 0.5);
    maxV = Math.max(maxV, e.meanD + 0.5);
  });

  const toX = (v) => padL + ((Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * (W - padL - padR);

  const x0 = toX(0);
  svg.appendChild(svgEl('line', { x1: x0, y1: 16, x2: x0, y2: H - 16, stroke: '#94A3B8', 'stroke-width': 1.2, 'stroke-dasharray': '4 3' }));
  svg.appendChild(svgEl('text', { x: x0, y: 12, 'text-anchor': 'middle', fill: '#64748B', 'font-size': 10, 'font-weight': 700 }, '0'));

  if (state.muDUnlocked) {
    const xM = toX(state.muDReal);
    svg.appendChild(svgEl('line', { x1: xM, y1: 16, x2: xM, y2: H - 16, stroke: '#0D9488', 'stroke-width': 2 }));
    svg.appendChild(svgEl('text', { x: xM, y: 12, 'text-anchor': 'middle', fill: '#0F766E', 'font-size': 10, 'font-weight': 800 }, `μD=${fmtSigned(state.muDReal, 2)}`));
  }

  const ordered = [...exps].reverse();
  ordered.forEach((e, idx) => {
    const y = topPad + idx * rowH + rowH / 2;
    const isSel = e.expNumber === state.selectedExpId;
    const g = svgEl('g', { class: 'hist-row-clickable' });
    g.addEventListener('click', () => {
      state.selectedExpId = e.expNumber;
      state.currentSample = e;
      updateAllViews();
    });

    g.appendChild(svgEl('rect', { class: 'row-bg', x: 2, y: y - rowH / 2 + 1, width: W - 4, height: rowH - 2, rx: 5, fill: isSel ? '#E8F0FE' : 'transparent' }));
    const col = e.hit === 1 ? '#059669' : '#DC2626';
    g.appendChild(svgEl('text', { x: 8, y: y + 4, fill: '#475569', 'font-size': 10.5, 'font-weight': 700 }, `#${e.expNumber}`));

    const xL = Number.isFinite(e.ciLow) ? toX(e.ciLow) : padL;
    const xU = Number.isFinite(e.ciHigh) ? toX(e.ciHigh) : W - padR;
    const xObs = toX(e.meanD);

    g.appendChild(svgEl('line', { x1: xL, y1: y, x2: xU, y2: y, stroke: col, 'stroke-width': isSel ? 3.2 : 2.1, 'stroke-linecap': 'round' }));
    g.appendChild(svgEl('circle', { cx: xObs, cy: y, r: isSel ? 4.2 : 3.2, fill: '#6D28D9' }));
    g.appendChild(svgEl('text', { x: W - 8, y: y + 4, 'text-anchor': 'end', fill: col, 'font-size': 10.5, 'font-weight': 800 }, `${e.hit}`));
    svg.appendChild(g);
  });
}

/* =========================================================
   VISTA 2 & VISTA 4: CURVA t DE STUDENT
   ========================================================= */

function drawTCurveIntoSVG(svg, df, alpha, tail, tObs, showNormal = false, height = 325) {
  svg.innerHTML = '';
  const W = 860, H = height;
  const padL = 48, padR = 30, padT = 26, padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const tCrit = tail === 'two' ? tInv(1 - alpha / 2, df) : tInv(1 - alpha, df);
  const absMax = Math.max(4.2, Math.ceil(Math.max(tCrit * 1.4, tObs !== null ? Math.min(9, Math.abs(tObs) * 1.15) : 4)));
  const xMin = -absMax, xMax = absMax;

  const steps = 260;
  const xs = [], ys = [];
  let maxY = 0;
  for (let i = 0; i <= steps; i++) {
    const x = xMin + (i / steps) * (xMax - xMin);
    const y = tPDF(x, df);
    xs.push(x); ys.push(y);
    if (y > maxY) maxY = y;
  }
  if (showNormal) maxY = Math.max(maxY, normalPDF(0));

  const toX = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const toY = (y) => padT + plotH - (y / (maxY * 1.12)) * plotH;
  const baseY = padT + plotH;

  svg.appendChild(svgEl('text', { x: padL, y: 17, fill: '#334155', 'font-size': 12, 'font-weight': 800 }, `Distribución t de Student (gl = ${df})`));

  const makeArea = (a, b) => {
    const lo = Math.max(xMin, a), hi = Math.min(xMax, b);
    if (hi <= lo) return '';
    const nPts = 90;
    let d = `M ${toX(lo)} ${baseY}`;
    for (let i = 0; i <= nPts; i++) {
      const xv = lo + (i / nPts) * (hi - lo);
      d += ` L ${toX(xv)} ${toY(tPDF(xv, df))}`;
    }
    return d + ` L ${toX(hi)} ${baseY} Z`;
  };

  // Zona no rechazo
  const nrLo = tail === 'two' || tail === 'left' ? -tCrit : xMin;
  const nrHi = tail === 'two' || tail === 'right' ? tCrit : xMax;
  const nrPath = makeArea(nrLo, nrHi);
  if (nrPath) svg.appendChild(svgEl('path', { d: nrPath, fill: 'rgba(59,130,246,0.22)' }));

  // Zonas rechazo
  if (tail === 'two' || tail === 'left') {
    const pL = makeArea(xMin, -tCrit);
    if (pL) svg.appendChild(svgEl('path', { d: pL, fill: 'rgba(220,38,38,0.42)' }));
  }
  if (tail === 'two' || tail === 'right') {
    const pR = makeArea(tCrit, xMax);
    if (pR) svg.appendChild(svgEl('path', { d: pR, fill: 'rgba(220,38,38,0.42)' }));
  }

  // Área valor-p
  if (tObs !== null && Number.isFinite(tObs)) {
    if (tail === 'right') {
      const pP = makeArea(tObs, xMax);
      if (pP) svg.appendChild(svgEl('path', { d: pP, fill: 'rgba(109,40,217,0.45)' }));
    } else if (tail === 'left') {
      const pP = makeArea(xMin, tObs);
      if (pP) svg.appendChild(svgEl('path', { d: pP, fill: 'rgba(109,40,217,0.45)' }));
    } else {
      const aObs = Math.abs(tObs);
      const p1 = makeArea(aObs, xMax), p2 = makeArea(xMin, -aObs);
      if (p1) svg.appendChild(svgEl('path', { d: p1, fill: 'rgba(109,40,217,0.45)' }));
      if (p2) svg.appendChild(svgEl('path', { d: p2, fill: 'rgba(109,40,217,0.45)' }));
    }
  }

  // Normal Z opcional
  if (showNormal) {
    let nD = `M ${toX(xs[0])} ${toY(normalPDF(xs[0]))}`;
    for (let i = 1; i < xs.length; i++) nD += ` L ${toX(xs[i])} ${toY(normalPDF(xs[i]))}`;
    svg.appendChild(svgEl('path', { d: nD, fill: 'none', stroke: '#0D9488', 'stroke-width': 1.8, 'stroke-dasharray': '5 4' }));
  }

  // Curva t
  let lineD = `M ${toX(xs[0])} ${toY(ys[0])}`;
  for (let i = 1; i < xs.length; i++) lineD += ` L ${toX(xs[i])} ${toY(ys[i])}`;
  svg.appendChild(svgEl('path', { d: lineD, fill: 'none', stroke: '#1E293B', 'stroke-width': 2.2 }));

  // Eje X
  svg.appendChild(svgEl('line', { x1: padL, y1: baseY, x2: W - padR, y2: baseY, stroke: '#475569', 'stroke-width': 1.4 }));
  const step = absMax <= 5 ? 1 : 2;
  for (let v = -Math.floor(absMax); v <= Math.floor(absMax); v += step) {
    const px = toX(v);
    svg.appendChild(svgEl('line', { x1: px, y1: baseY, x2: px, y2: baseY + 5, stroke: '#64748B' }));
    svg.appendChild(svgEl('text', { x: px, y: baseY + 19, 'text-anchor': 'middle', fill: '#475569', 'font-size': 11, 'font-weight': 600 }, `${v}`));
  }

  // Líneas críticas
  if (tail === 'two' || tail === 'left') {
    const xc = toX(-tCrit);
    svg.appendChild(svgEl('line', { x1: xc, y1: padT, x2: xc, y2: baseY, stroke: '#DC2626', 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
    svg.appendChild(svgEl('text', { x: xc - 5, y: padT + 14, 'text-anchor': 'end', fill: '#B91C1C', 'font-size': 11, 'font-weight': 800 }, `−${fmt(tCrit, 4)}`));
  }
  if (tail === 'two' || tail === 'right') {
    const xc = toX(tCrit);
    svg.appendChild(svgEl('line', { x1: xc, y1: padT, x2: xc, y2: baseY, stroke: '#DC2626', 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
    svg.appendChild(svgEl('text', { x: xc + 5, y: padT + 14, fill: '#B91C1C', 'font-size': 11, 'font-weight': 800 }, `t_crit = ${fmt(tCrit, 4)}`));
  }

  // Línea t_obs
  if (tObs !== null && Number.isFinite(tObs)) {
    const clamped = Math.max(xMin, Math.min(xMax, tObs));
    const xo = toX(clamped);
    svg.appendChild(svgEl('line', { x1: xo, y1: padT, x2: xo, y2: baseY, stroke: '#6D28D9', 'stroke-width': 2.6 }));
    svg.appendChild(svgEl('text', {
      x: xo + (xo > W - 150 ? -6 : 6), y: padT + 31,
      'text-anchor': xo > W - 150 ? 'end' : 'start',
      fill: '#6D28D9', 'font-size': 11.5, 'font-weight': 800
    }, `t_obs = ${fmt(tObs, 4)}`));
  }
}

function renderTDistSVG() {
  const df = state.tDf, alpha = state.tAlpha, tail = state.tTail;
  const tObs = state.showSampleOnT && state.currentSample ? state.currentSample.tObs : null;
  drawTCurveIntoSVG(document.getElementById('svg-tdist'), df, alpha, tail, tObs, state.showNormalOnT, 325);

  const tCrit = tail === 'two' ? tInv(1 - alpha / 2, df) : tInv(1 - alpha, df);
  document.getElementById('tvc-norej-title').textContent = `1 − α = ${Math.round((1 - alpha) * 100)} %`;
  document.getElementById('tvc-norej-desc').textContent =
    tail === 'two'
      ? `No rechazo: [−${fmt(tCrit, 4)}, +${fmt(tCrit, 4)}]`
      : tail === 'right'
        ? `No rechazo: (−∞, ${fmt(tCrit, 4)}]`
        : `No rechazo: [−${fmt(tCrit, 4)}, +∞)`;

  document.getElementById('tvc-rej-title').textContent = `α = ${fmt(alpha * 100, 0)} %`;
  document.getElementById('tvc-rej-desc').textContent =
    tail === 'two'
      ? `RC: |t| > ${fmt(tCrit, 4)}`
      : tail === 'right'
        ? `RC: (${fmt(tCrit, 4)}, +∞)`
        : `RC: (−∞, −${fmt(tCrit, 4)})`;

  if (tObs !== null) {
    const pVal = tail === 'right' ? 1 - tCDF(tObs, df) : tail === 'left' ? tCDF(tObs, df) : 2 * (1 - tCDF(Math.abs(tObs), df));
    document.getElementById('tvc-obs-title').textContent = `t_obs = ${fmt(tObs, 3)} · p = ${fmtPval(pVal)}`;
    document.getElementById('tvc-obs-desc').textContent = pVal < alpha
      ? 't_obs cae en la región crítica → se rechaza H₀.'
      : 't_obs queda en zona de no rechazo → no se rechaza H₀.';
  } else {
    document.getElementById('tvc-obs-title').textContent = 'Sin muestra activa';
    document.getElementById('tvc-obs-desc').textContent = 'Extrae una muestra en la Pestaña 1 para proyectar t_obs aquí.';
  }
}

/* =========================================================
   VISTA 3: ESQUEMA VISUAL DE LOS 3 CASOS ALREDEDOR DE 0
   ========================================================= */

function renderThreeCasesSVG() {
  const svg = document.getElementById('svg-three-cases');
  svg.innerHTML = '';
  const W = 540, H = 190, x0 = 260;

  svg.appendChild(svgEl('line', { x1: x0, y1: 18, x2: x0, y2: H - 22, stroke: '#64748B', 'stroke-width': 2, 'stroke-dasharray': '5 4' }));
  svg.appendChild(svgEl('text', { x: x0, y: H - 6, 'text-anchor': 'middle', fill: '#334155', 'font-size': 11.5, 'font-weight': 800 }, '0 (μX = μY)'));

  const cases = [
    { y: 46, a: 300, b: 455, mid: 377, color: '#1E40AF', label: 'Todo > 0  →  Estrés disminuyó (μD > 0)' },
    { y: 98, a: 185, b: 345, mid: 265, color: '#B45309', label: 'Contiene 0  →  Sin evidencia de cambio' },
    { y: 150, a: 72, b: 220, mid: 146, color: '#0D9488', label: 'Todo < 0  →  Estrés aumentó (μD < 0)' }
  ];

  cases.forEach((c) => {
    svg.appendChild(svgEl('line', { x1: c.a, y1: c.y, x2: c.b, y2: c.y, stroke: c.color, 'stroke-width': 5, 'stroke-linecap': 'round' }));
    svg.appendChild(svgEl('line', { x1: c.a, y1: c.y - 8, x2: c.a, y2: c.y + 8, stroke: c.color, 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('line', { x1: c.b, y1: c.y - 8, x2: c.b, y2: c.y + 8, stroke: c.color, 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('circle', { cx: c.mid, cy: c.y, r: 5.5, fill: '#FFFFFF', stroke: c.color, 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('text', { x: 16, y: c.y - 13, fill: c.color, 'font-size': 11.5, 'font-weight': 800 }, c.label));
  });
}

/* =========================================================
   VISTA 4: EJERCICIO DE CLASE (TABLA DE FRECUENCIAS EDITABLE)
   ========================================================= */

function renderClassExView() {
  const tbody = document.getElementById('class-freq-tbody');
  const tfoot = document.getElementById('class-freq-tfoot');
  tbody.innerHTML = '';

  let n = 0, sumDf = 0, sumD2f = 0;
  state.classRows.forEach((row, idx) => {
    const dfVal = row.d * row.f;
    const d2fVal = row.d * row.d * row.f;
    n += row.f;
    sumDf += dfVal;
    sumD2f += d2fVal;

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${row.d < 0 ? '−' + Math.abs(row.d) : row.d}</strong></td>
      <td><input type="number" class="freq-input" data-ridx="${idx}" min="0" max="200" step="1" value="${row.f}"></td>
      <td>${dfVal < 0 ? '−' + Math.abs(dfVal) : dfVal}</td>
      <td>${d2fVal}</td>
      <td style="font-size:0.8rem;color:#526071;">${row.desc}</td>
    `;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll('.freq-input').forEach((inp) => {
    inp.addEventListener('input', (e) => {
      const idx = parseInt(e.target.dataset.ridx, 10);
      state.classRows[idx].f = Math.max(0, parseInt(e.target.value, 10) || 0);
      renderClassExView();
    });
  });

  tfoot.innerHTML = `
    <tr>
      <td>Total</td>
      <td>${n}</td>
      <td>${sumDf}</td>
      <td>${sumD2f}</td>
      <td>gl = ${Math.max(0, n - 1)}</td>
    </tr>
  `;

  const panel = document.getElementById('ex-results-panel');
  if (n < 2) {
    panel.innerHTML = '<div class="ex-step-box">Se requieren al menos n = 2 observaciones para calcular S_D y t.</div>';
    return;
  }

  const df = n - 1;
  const meanD = sumDf / n;
  const varD = Math.max(1e-9, (sumD2f - n * meanD * meanD) / df);
  const sdD = Math.sqrt(varD);
  const se = sdD / Math.sqrt(n);

  const alpha = parseFloat(document.getElementById('ex-alpha').value) || 0.05;
  const tail = document.getElementById('ex-tail').value || 'right';
  const confPct = Math.round((1 - alpha) * 100);

  const tBi = tInv(1 - alpha / 2, df);
  const marginBi = tBi * se;
  const ciLo = meanD - marginBi;
  const ciHi = meanD + marginBi;

  const tObs = meanD / se;
  const tCrit = tail === 'two' ? tBi : tInv(1 - alpha, df);
  const pVal = tail === 'right' ? 1 - tCDF(tObs, df) : tail === 'left' ? tCDF(tObs, df) : 2 * (1 - tCDF(Math.abs(tObs), df));
  const reject = tail === 'two' ? Math.abs(tObs) > tCrit : tail === 'right' ? tObs > tCrit : tObs < -tCrit;

  panel.innerHTML = `
    <div class="ex-step-box">
      <div class="ex-step-title">Pasos 2 y 3 · Descriptivos de Dᵢ</div>
      <div id="ex-tex-desc"></div>
    </div>
    <div class="ex-step-box">
      <div class="ex-step-title">Pasos 4–6 · Intervalo de confianza bilateral (${confPct} %)</div>
      <div id="ex-tex-ci"></div>
    </div>
    <div class="ex-step-box">
      <div class="ex-step-title">Pasos 7–11 · Contraste de hipótesis (α = ${fmt(alpha * 100, 0)} %)</div>
      <div id="ex-tex-test"></div>
      <div style="margin-top:0.5rem;">
        <span class="verdict-badge ${reject ? 'verdict-miss' : 'verdict-hit'}">
          ${reject ? '✓ Se rechaza H₀ (diferencia estadísticamente significativa)' : 'No se rechaza H₀ (sin evidencia suficiente)'}
        </span>
      </div>
    </div>
  `;

  renderTexInto(
    document.getElementById('ex-tex-desc'),
    `\\bar{D}=\\frac{${sumDf}}{${n}}=${fmt(meanD, 4)},\\quad S_D^2=${fmt(varD, 4)},\\quad S_D=${fmt(sdD, 4)},\\quad SE=${fmt(se, 4)}`,
    false
  );
  renderTexInto(
    document.getElementById('ex-tex-ci'),
    `t_{${fmt(1 - alpha / 2, 3)};\\,${df}}=${fmt(tBi, 4)},\\quad E=${fmt(marginBi, 4)} \\;\\Rightarrow\\; IC_{${confPct}\\%}=(${fmt(ciLo, 4)};\\;${fmt(ciHi, 4)})`,
    false
  );
  renderTexInto(
    document.getElementById('ex-tex-test'),
    `t_{\\text{obs}}=${fmt(tObs, 4)},\\quad t_{\\text{crit}}=${fmt(tCrit, 4)},\\quad p=${fmtPval(pVal)}`,
    false
  );

  drawTCurveIntoSVG(document.getElementById('svg-class-t'), df, alpha, tail, tObs, false, 250);
}

/* =========================================================
   VISTA 5: POBLACIÓN REAL (HISTOGRAMA DE DIFERENCIAS D)
   ========================================================= */

function renderPopulationSVG() {
  const svg = document.getElementById('svg-population');
  svg.innerHTML = '';
  const W = 860, H = 320, padL = 54, padR = 30, padT = 36, padB = 46;

  if (!state.muDUnlocked) {
    svg.appendChild(svgEl('rect', { x: 160, y: 92, width: 540, height: 120, rx: 16, fill: '#F8FAFC', stroke: '#CBD5E1', 'stroke-dasharray': '6 4' }));
    svg.appendChild(svgEl('text', { x: W / 2, y: 142, 'text-anchor': 'middle', fill: '#334155', 'font-size': 16, 'font-weight': 800 }, '🔒 Población real de diferencias oculta'));
    svg.appendChild(svgEl('text', { x: W / 2, y: 170, 'text-anchor': 'middle', fill: '#64748B', 'font-size': 13, 'font-weight': 600 }, 'Extrae y verifica tu primera muestra en la Pestaña 1 para revelar la distribución real de D = X − Y.'));
    return;
  }

  const minX = state.muDReal - 4 * state.sdDReal;
  const maxX = state.muDReal + 4 * state.sdDReal;
  const bins = 44;
  const counts = new Float64Array(bins);
  for (let i = 0; i < POP_SIZE; i++) {
    const idx = Math.floor(((state.popD[i] - minX) / (maxX - minX)) * bins);
    if (idx >= 0 && idx < bins) counts[idx]++;
  }
  let maxC = 1;
  for (let b = 0; b < bins; b++) if (counts[b] > maxC) maxC = counts[b];

  const plotW = W - padL - padR, plotH = H - padT - padB, baseY = padT + plotH;
  const toX = (v) => padL + ((Math.max(minX, Math.min(maxX, v)) - minX) / (maxX - minX)) * plotW;
  const toY = (c) => padT + plotH - (c / (maxC * 1.12)) * plotH;
  const bw = plotW / bins;

  for (let b = 0; b < bins; b++) {
    const x = padL + b * bw;
    svg.appendChild(svgEl('rect', {
      x: x + 0.5, y: toY(counts[b]), width: Math.max(1, bw - 1), height: baseY - toY(counts[b]),
      fill: 'rgba(30,64,175,0.34)', stroke: 'rgba(30,64,175,0.55)', 'stroke-width': 0.7
    }));
  }

  // Eje X
  svg.appendChild(svgEl('line', { x1: padL, y1: baseY, x2: W - padR, y2: baseY, stroke: '#475569', 'stroke-width': 1.4 }));
  for (let t = Math.ceil(minX); t <= Math.floor(maxX); t++) {
    const x = toX(t);
    svg.appendChild(svgEl('line', { x1: x, y1: baseY, x2: x, y2: baseY + 5, stroke: '#64748B' }));
    svg.appendChild(svgEl('text', { x, y: baseY + 19, 'text-anchor': 'middle', fill: '#475569', 'font-size': 11, 'font-weight': t === 0 ? 800 : 600 }, `${t}`));
  }
  svg.appendChild(svgEl('text', { x: W / 2, y: H - 8, 'text-anchor': 'middle', fill: '#334155', 'font-size': 12, 'font-weight': 700 }, 'Diferencia individual de estrés D = X − Y (positivo = mejora)'));

  // Línea 0 y línea μD real
  const x0 = toX(0);
  svg.appendChild(svgEl('line', { x1: x0, y1: padT, x2: x0, y2: baseY, stroke: '#64748B', 'stroke-width': 1.5, 'stroke-dasharray': '5 4' }));

  const xMu = toX(state.muDReal);
  svg.appendChild(svgEl('line', { x1: xMu, y1: padT, x2: xMu, y2: baseY, stroke: '#0D9488', 'stroke-width': 2.6 }));
  svg.appendChild(svgEl('text', { x: padL, y: 20, fill: '#0F766E', 'font-size': 12, 'font-weight': 800 }, `Población real: μD = ${fmtSigned(state.muDReal, 2)} · σD = ${fmt(state.sdDReal, 2)}`));

  if (state.currentSample) {
    const xBar = toX(state.currentSample.meanD);
    svg.appendChild(svgEl('line', { x1: xBar, y1: padT, x2: xBar, y2: baseY, stroke: '#6D28D9', 'stroke-width': 2.2, 'stroke-dasharray': '4 3' }));
    svg.appendChild(svgEl('text', { x: W - padR, y: 20, 'text-anchor': 'end', fill: '#6D28D9', 'font-size': 12, 'font-weight': 800 }, `Muestra actual: D̄ = ${fmtSigned(state.currentSample.meanD, 2)} · SD = ${fmt(state.currentSample.sdD, 2)}`));
  }
}

/* =========================================================
   SIMULACIÓN EN LOTES SECUENCIALES (+5 / +20)
   ========================================================= */

function runBatch(count) {
  if (state.batchTimer) clearInterval(state.batchTimer);
  let done = 0;
  const step = () => {
    const s = drawPairedSample();
    verifySampleObj(s);
    state.currentSample = s;
    updateAllViews();
    done++;
    if (done >= count) {
      clearInterval(state.batchTimer);
      state.batchTimer = null;
    }
  };
  step();
  if (count > 1) state.batchTimer = setInterval(step, 90);
}

/* =========================================================
   EVENTOS E INICIALIZACIÓN
   ========================================================= */

function bindEvents() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => { b.classList.remove('active'); b.setAttribute('aria-selected', 'false'); });
      document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      document.getElementById(`view-${btn.dataset.tab}`).classList.add('active');
      updateAllViews();
    });
  });

  document.querySelectorAll('#conf-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#conf-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.confLevel = parseFloat(btn.dataset.conf);
      state.tAlpha = Math.round((1 - state.confLevel) * 100) / 100;
      syncTViewControls();
      recalculateAll();
      updateAllViews();
    });
  });

  document.querySelectorAll('#tail-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#tail-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.tailType = btn.dataset.tail;
      state.tTail = state.tailType;
      syncTViewControls();
      recalculateAll();
      updateAllViews();
    });
  });

  const syncN = () => {
    state.n = Math.max(5, Math.min(300, parseInt(document.getElementById('input-n').value, 10) || 30));
    state.tDf = state.n - 1;
    document.getElementById('in-t-df').value = state.tDf;
    document.querySelectorAll('#n-quick-pills .pill-btn').forEach((b) => {
      b.classList.toggle('active', parseInt(b.dataset.npill, 10) === state.n);
    });
    updateControlsState();
    renderTDistSVG();
  };

  document.getElementById('input-n').addEventListener('change', syncN);
  document.querySelectorAll('#n-quick-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.getElementById('input-n').value = btn.dataset.npill;
      syncN();
    });
  });

  document.getElementById('btn-draw').addEventListener('click', () => {
    state.currentSample = drawPairedSample();
    state.selectedExpId = null;
    updateAllViews();
  });

  document.getElementById('btn-verify').addEventListener('click', () => {
    if (state.currentSample && !state.currentSample.verified) {
      verifySampleObj(state.currentSample);
      updateAllViews();
    }
  });

  document.getElementById('btn-quick-one').addEventListener('click', () => runBatch(1));
  document.getElementById('btn-quick-five').addEventListener('click', () => runBatch(5));
  document.getElementById('btn-quick-twenty').addEventListener('click', () => runBatch(20));

  document.getElementById('btn-clear-history').addEventListener('click', () => {
    if (state.batchTimer) clearInterval(state.batchTimer);
    state.experiments = [];
    state.currentSample = null;
    state.selectedExpId = null;
    updateAllViews();
  });

  document.getElementById('select-scenario').addEventListener('change', (e) => {
    state.scenario = e.target.value;
    generatePopulation(false);
    updateAllViews();
  });

  document.getElementById('btn-new-pop').addEventListener('click', () => {
    if (state.batchTimer) clearInterval(state.batchTimer);
    generatePopulation(false);
    updateAllViews();
  });

  // Controles Vista 2 (Distribución t)
  document.querySelectorAll('#t-alpha-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#t-alpha-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.tAlpha = parseFloat(btn.dataset.talpha);
      renderTDistSVG();
    });
  });

  document.querySelectorAll('#t-tail-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#t-tail-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.tTail = btn.dataset.ttail;
      renderTDistSVG();
    });
  });

  document.getElementById('in-t-df').addEventListener('input', (e) => {
    state.tDf = Math.max(1, Math.min(300, parseInt(e.target.value, 10) || 29));
    renderTDistSVG();
  });
  document.getElementById('chk-show-normal').addEventListener('change', (e) => {
    state.showNormalOnT = e.target.checked;
    renderTDistSVG();
  });
  document.getElementById('chk-show-sample-t').addEventListener('change', (e) => {
    state.showSampleOnT = e.target.checked;
    renderTDistSVG();
  });

  // Controles Vista 4 (Ejercicio de clase)
  document.getElementById('ex-alpha').addEventListener('change', renderClassExView);
  document.getElementById('ex-tail').addEventListener('change', renderClassExView);
  document.getElementById('btn-reset-class-ex').addEventListener('click', () => {
    state.classRows = CLASS_DEFAULT_ROWS.map((r) => ({ ...r }));
    document.getElementById('ex-alpha').value = '0.05';
    document.getElementById('ex-tail').value = 'right';
    renderClassExView();
  });
}

function syncTViewControls() {
  document.querySelectorAll('#t-alpha-pills .pill-btn').forEach((b) => {
    b.classList.toggle('active', Math.abs(parseFloat(b.dataset.talpha) - state.tAlpha) < 1e-6);
  });
  document.querySelectorAll('#t-tail-pills .pill-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.ttail === state.tTail);
  });
}

window.addEventListener('DOMContentLoaded', () => {
  generatePopulation(true);
  bindEvents();
  updateAllViews();
  setTimeout(renderAllMath, 180);
});
