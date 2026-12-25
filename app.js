// beamcheck viewer: one held-out scan at a time, real and simulated, every firing placed along its beam.
// Data comes from demo/export.py: data/manifest.json and one gzipped file of uint16 millimetre ranges per scan.
import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const LADDER = ['A', 'B1', 'B2', 'C', 'floor'];
const NAMES = { A: 'Generic XT32', B1: '+ unit calibration', B2: '+ lens offset', C: '+ robot motion', floor: 'Scene alone' };
const CODES = { A: 'A', B1: 'B1', B2: 'B2', C: 'C', floor: 'Floor' };
const CLASS_COLORS = ['#3a3d43', '#9aa6b2', '#c9a874', '#6fbf5c', '#2f8f52', '#e0855c', '#7fd3ea', '#e7c64c', '#b07dc8']; // 0 = unlabelled
const REAL = '#ebe7df', SIM = '#3fd0e8', MISSED = '#b58cff';
const RAMP = [[0, '#f4f1ea'], [2, '#c9c4ba'], [5, '#ffb02e'], [15, '#ff5f2a'], [40, '#ff2d4a']]; // cm -> colour: under the bar reads pale, error reads hot
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

const man = await (await fetch('data/manifest.json')).json();
const { rings: R, steps: S } = man.beam;
const N = R * S;
const firstStamp = man.scans[0].stamp;

// ---------------------------------------------------------------- beam directions (sensor frame)
const dir = new Float32Array(N * 3);
for (let r = 0; r < R; r++) {
  const el = man.beam.elevation[r] * Math.PI / 180, ce = Math.cos(el), se = Math.sin(el);
  for (let b = 0; b < S; b++) {
    const az = (man.beam.split_az + b * man.beam.az_step + man.beam.azimuth_offset[r]) * Math.PI / 180;
    const i = (r * S + b) * 3;
    dir[i] = ce * Math.sin(az); dir[i + 1] = ce * Math.cos(az); dir[i + 2] = se;
  }
}

// ---------------------------------------------------------------- renderer, scene, camera
const canvas = $('gl');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x07080a, 1);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 600);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 3;
controls.maxDistance = 140;
controls.maxPolarAngle = Math.PI * 0.495;

const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(dir, 3));
const attr = (name) => { const a = new THREE.BufferAttribute(new Float32Array(N), 1); a.setUsage(THREE.DynamicDrawUsage); geo.setAttribute(name, a); return a; };
const aReal = attr('rReal'), aFrom = attr('rFrom'), aTo = attr('rTo'), aCls = attr('cls');

const col = (h) => new THREE.Color(h);
const uniforms = {
  uT: { value: 1 }, uMode: { value: 0 }, uPR: { value: renderer.getPixelRatio() }, uSize: { value: 1 },
  uShow: { value: new THREE.Vector3(1, 1, 1) }, uFloor: { value: 0 },
  uCls: { value: CLASS_COLORS.map(col) },
  uRampC: { value: RAMP.map(([, h]) => col(h)) }, uRampV: { value: RAMP.map(([v]) => Math.log(1 + v) / Math.log(41)) },
  uReal: { value: col(REAL) }, uSim: { value: col(SIM) }, uMissed: { value: col(MISSED) },
};
const vert = (isSim) => /* glsl */`
  attribute float rReal; attribute float rFrom; attribute float rTo; attribute float cls;
  uniform float uT, uMode, uPR, uSize, uFloor; uniform vec3 uShow;
  uniform vec3 uCls[9]; uniform vec3 uRampC[5]; uniform float uRampV[5];
  uniform vec3 uReal, uSim, uMissed;
  varying vec3 vCol;
  vec3 ramp(float cm) {
    float t = clamp(log(1.0 + cm) / log(41.0), 0.0, 1.0);
    vec3 c = uRampC[0];
    for (int i = 1; i < 5; i++) c = mix(c, uRampC[i], clamp((t - uRampV[i - 1]) / (uRampV[i] - uRampV[i - 1]), 0.0, 1.0));
    return c;
  }
  void main() {
    float rs = (rFrom > 0.0 && rTo > 0.0) ? mix(rFrom, rTo, uT) : (uT < 0.5 ? rFrom : rTo);
    bool show; float r; vec3 c = uReal; float grow = 1.0;
    ${isSim ? `
    r = rs; show = r > 0.0;
    if (uMode < 0.5) { show = show && rReal <= 0.0 && uShow.z > 0.5 && uFloor < 0.5; c = uSim; }
    else if (uMode < 1.5) { c = uSim; }
    else { show = false; }` : `
    r = rReal; show = r > 0.0;
    if (uMode < 0.5) {
      if (rs <= 0.0) { c = uMissed; show = show && uShow.y > 0.5; grow = 1.15; }
      else { c = ramp(abs(rs - rReal) * 100.0); show = show && uShow.x > 0.5; }
    } else if (uMode < 1.5) { c = uReal; }
    else { c = uCls[int(cls + 0.5)]; }`}
    vec4 mv = modelViewMatrix * vec4(position * r, 1.0);
    gl_Position = show ? projectionMatrix * mv : vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = show ? uPR * grow * clamp(uSize * 46.0 / -mv.z, 1.3, 4.6) : 0.0;
    vCol = c;
  }`;
const frag = /* glsl */`
  varying vec3 vCol;
  void main() { vec2 p = gl_PointCoord * 2.0 - 1.0; if (dot(p, p) > 1.0) discard; gl_FragColor = vec4(vCol, 1.0); }`;
const cloud = new THREE.Group();
for (const isSim of [false, true]) {
  const m = new THREE.ShaderMaterial({ uniforms, vertexShader: vert(isSim), fragmentShader: frag });
  const p = new THREE.Points(geo, m);
  p.frustumCulled = false;
  p.renderOrder = isSim ? 1 : 0;
  cloud.add(p);
}
scene.add(cloud);

// ground furniture: range rings and the robot, levelled, at the ground under the sensor
const ground = new THREE.Group();
const ringMat = new THREE.LineBasicMaterial({ color: 0x2a2d33 });
for (const rr of [10, 20, 40]) {
  const pts = []; for (let i = 0; i <= 128; i++) { const a = i / 128 * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a) * rr, Math.sin(a) * rr, 0)); }
  ground.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
}
const robot = new THREE.Group();
robot.add(new THREE.Mesh(new THREE.RingGeometry(0.32, 0.42, 40), new THREE.MeshBasicMaterial({ color: 0xffb02e, side: THREE.DoubleSide })));
robot.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0.42, 0, 0), new THREE.Vector3(1.6, 0, 0)]), new THREE.LineBasicMaterial({ color: 0xffb02e })));
ground.add(robot);
scene.add(ground);

// ---------------------------------------------------------------- state
const state = { scan: 0, step: 'A', mode: 'error', data: null, shown: null, heading: 0, ground: -0.7, anim: null, ladderTimer: null, walkTimer: null };
const cache = new Map();

async function fetchScan(k) {
  if (cache.has(k)) return cache.get(k);
  const p = (async () => {
    const res = await fetch('data/' + man.scans[k].file);
    if (!res.ok) throw new Error(res.status);
    const buf = await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    const u16 = new Uint16Array(buf, 0, N * man.layers.length);
    const layers = {};
    man.layers.forEach((name, i) => { layers[name] = u16.subarray(i * N, (i + 1) * N); });
    return { layers, cls: new Uint8Array(buf, N * 2 * man.layers.length, N) };
  })();
  cache.set(k, p);
  p.catch(() => cache.delete(k));
  return p;
}

const setRanges = (a, u16) => { const v = a.array; for (let i = 0; i < N; i++) v[i] = u16[i] / 1000; a.needsUpdate = true; };

function headingAt(k) {
  // direction of travel from the walk around this scan, in the map's xy
  const s = man.scans[k], P = man.path;
  let j = P.findIndex((p) => Math.hypot(p[0] - s.pos[0], p[1] - s.pos[1], p[2] - s.pos[2]) < 1e-3);
  if (j < 0) j = 0;
  const a = P[Math.max(0, j - 2)], b = P[Math.min(P.length - 1, j + 2)];
  const dx = b[0] - a[0], dy = b[1] - a[1];
  return Math.hypot(dx, dy) > 0.2 ? Math.atan2(dy, dx) : state.heading;
}

function groundUnder(real, q) {
  // 15th percentile height of returns 2-10 m away (after levelling): the ground under the sensor
  const v = new THREE.Vector3(), zs = [];
  for (let i = 0; i < N; i += 3) {
    const r = real[i] / 1000; if (!r) continue;
    v.set(dir[i * 3] * r, dir[i * 3 + 1] * r, dir[i * 3 + 2] * r).applyQuaternion(q);
    const h = Math.hypot(v.x, v.y); if (h > 2 && h < 10) zs.push(v.z);
  }
  if (zs.length < 50) return -0.7;
  zs.sort((a, b) => a - b);
  return zs[Math.floor(zs.length * 0.15)];
}

async function showScan(k, { keepView = true } = {}) {
  state.scan = k;
  $('scan').value = k;
  const s = man.scans[k];
  const d = await fetchScan(k);
  if (state.scan !== k) return;
  state.data = d;
  const q = new THREE.Quaternion(s.quat[0], s.quat[1], s.quat[2], s.quat[3]);
  cloud.quaternion.copy(q);
  setRanges(aReal, d.layers.real);
  const cv = aCls.array; for (let i = 0; i < N; i++) cv[i] = d.cls[i]; aCls.needsUpdate = true;
  setRanges(aFrom, d.layers[state.step]); setRanges(aTo, d.layers[state.step]);
  uniforms.uT.value = 1;
  state.heading = headingAt(k);
  state.ground = groundUnder(d.layers.real, q);
  ground.position.z = state.ground;
  robot.rotation.z = state.heading;
  if (!keepView) resetView();
  renderPanel();
  for (const n of [k + 1, k + 2]) if (n < man.scans.length) fetchScan(n).catch(() => {});
}

function setStep(step, { animate = true } = {}) {
  if (!state.data) { state.step = step; return; }
  const from = state.step;
  state.step = step;
  uniforms.uFloor.value = step === 'floor' ? 1 : 0;
  // start from what is on screen now
  if (animate && !reduced && from !== step) {
    const cur = aFrom.array, to = aTo.array, t = uniforms.uT.value;
    for (let i = 0; i < N; i++) { const a = cur[i], b = to[i]; cur[i] = a > 0 && b > 0 ? a + (b - a) * t : (t < 0.5 ? a : b); }
    aFrom.needsUpdate = true;
    setRanges(aTo, state.data.layers[step]);
    uniforms.uT.value = 0;
    state.anim = { t0: performance.now(), dur: 700 };
  } else {
    setRanges(aFrom, state.data.layers[step]); setRanges(aTo, state.data.layers[step]);
    uniforms.uT.value = 1; state.anim = null;
  }
  renderPanel();
}

function resetView() {
  const h = state.heading, back = new THREE.Vector3(-Math.cos(h), -Math.sin(h), 0);
  const ahead = new THREE.Vector3(Math.cos(h), Math.sin(h), 0).multiplyScalar(5);
  controls.target.set(ahead.x, ahead.y, state.ground + 0.5);
  camera.position.set(back.x * 24 + ahead.x, back.y * 24 + ahead.y, state.ground + 14);
  controls.update();
}

// ---------------------------------------------------------------- panel
const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? '–' : v.toFixed(d));
const pct = (v) => (v == null ? '–' : (v * 100).toFixed(1) + '%');
function rampHex(cm) {
  const t = Math.min(1, Math.log(1 + cm) / Math.log(41));
  let c = new THREE.Color(RAMP[0][1]);
  for (let i = 1; i < RAMP.length; i++) {
    const t0 = Math.log(1 + RAMP[i - 1][0]) / Math.log(41), t1 = Math.log(1 + RAMP[i][0]) / Math.log(41);
    c = c.lerp(new THREE.Color(RAMP[i][1]), Math.min(1, Math.max(0, (t - t0) / (t1 - t0))));
  }
  return '#' + c.getHexString();
}

function counts() {
  const d = state.data, real = d.layers.real, sim = d.layers[state.step];
  let matched = 0, missed = 0, phantom = 0;
  const cls = new Array(9).fill(0);
  for (let i = 0; i < N; i++) {
    const a = real[i] > 0, b = sim[i] > 0;
    if (a && b) matched++; else if (a) missed++; else if (b) phantom++;
    if (a) cls[d.cls[i]]++;
  }
  return { matched, missed, phantom, cls };
}

function renderPanel() {
  const s = man.scans[state.scan];
  const meds = LADDER.map((k) => s.stats[k].median ?? 0);
  const max = Math.max(20, Math.ceil(Math.max(...meds) / 5) * 5);
  $('scaleMax').textContent = `${max} cm`;
  const lad = $('ladder');
  if (!lad.children.length) {
    lad.innerHTML = LADDER.map((k) => `<li class="${k === 'floor' ? 'floor' : ''}"><button data-step="${k}">
      <span class="code">${CODES[k]}</span><span class="name">${NAMES[k]}</span><span class="val"></span>
      <span class="track"><span class="fill"></span><span class="barline"></span></span></button></li>`).join('');
  }
  LADDER.forEach((k, i) => {
    const btn = lad.children[i].firstElementChild, v = s.stats[k].median;
    btn.setAttribute('aria-pressed', String(k === state.step));
    btn.querySelector('.val').textContent = `${fmt(v)} cm`;
    const f = btn.querySelector('.fill');
    f.style.width = `${Math.min(100, (v || 0) / max * 100)}%`;
    f.style.background = rampHex(v || 0);
    btn.querySelector('.barline').style.left = `${2 / max * 100}%`;
  });
  document.querySelector('.bar-note').style.left = `${2 / max * 100}%`;

  const st = s.stats[state.step], ms = man.mission_scores, k = state.step;
  $('readTitle').textContent = `This scan · ${CODES[k]}`;
  const rows = [
    ['Median error', `${fmt(st.median)} cm`, `${fmt(ms.all?.[k]?.median)} cm`],
    ['Median, hard surfaces', `${fmt(st.hard_median)} cm`, `${fmt(ms.hard?.[k]?.median)} cm`],
    ['90th percentile', `${fmt(st.p90, 0)} cm`, ''],
    ['Missed returns', pct(st.missed), pct(ms.all?.[k]?.missed)],
    ['Invented returns', k === 'floor' ? 'none by design' : pct(st.phantom), k === 'floor' ? '' : pct(ms.all?.[k]?.phantom)],
  ];
  $('reads').innerHTML = rows.map(([a, b, c]) => `<dt>${a}</dt><dd>${b}</dd><dd class="m">${c}</dd>`).join('');

  renderLegend();

  const t = s.stamp - firstStamp, mm = Math.floor(t / 60), ss = Math.round(t % 60);
  $('scanLabel').textContent = `Scan ${s.index.toLocaleString()} · ${mm} min ${String(ss).padStart(2, '0')} s into the walk`;
  $('scanMeta').textContent = `${s.speed.toFixed(2)} m/s · turning ${Math.abs(s.turn_dps).toFixed(0)}°/s · ${state.scan + 1} of ${man.scans.length}`;

  const camB = $('camBlock');
  if (s.image) { camB.classList.remove('none'); $('camImg').src = 'data/' + s.image; $('camNote').textContent = `${Math.round(s.camera_gap_s * 1000)} ms from the scan`; }
  else { camB.classList.add('none'); $('camNote').textContent = 'no frame within 0.25 s of this scan'; }
  renderMap();
}

function renderLegend() {
  const c = counts(), n = (x) => x.toLocaleString(), on = (i) => uniforms.uShow.value.getComponent(i) > 0.5;
  let html = '';
  if (state.mode === 'error') {
    const ramp = `linear-gradient(90deg, ${RAMP.map(([v, h]) => `${h} ${(Math.log(1 + v) / Math.log(41) * 100).toFixed(1)}%`).join(', ')})`;
    html += `<li><button aria-pressed="${on(0)}" data-show="0" class="grow"><span style="display:block"><span class="ramp" style="display:block;background:${ramp}"></span>
      <span class="ramp-l"><span>0</span><span>2</span><span>5</span><span>15</span><span>40+ cm</span></span></span></button></li>`;
    html += `<li><button aria-pressed="${on(0)}" data-show="0"><span class="sw" style="background:${RAMP[3][1]}"></span>Both hit: coloured by range error</button><span class="cnt">${n(c.matched)}</span></li>`;
    html += `<li><button aria-pressed="${on(1)}" data-show="1"><span class="sw" style="background:${MISSED}"></span>Missed: real return, none simulated</button><span class="cnt">${n(c.missed)}</span></li>`;
    html += state.step === 'floor'
      ? `<li class="dim"><span class="sw" style="background:${SIM};opacity:.35"></span>Invented: none, the floor casts only real beams</li>`
      : `<li><button aria-pressed="${on(2)}" data-show="2"><span class="sw" style="background:${SIM}"></span>Invented: simulated, none real</button><span class="cnt">${n(c.phantom)}</span></li>`;
  } else if (state.mode === 'overlay') {
    html += `<li><span class="sw" style="background:${REAL}"></span>Real sensor</li><li><span class="sw" style="background:${SIM}"></span>Simulated, step ${CODES[state.step]}</li>`;
  } else {
    const names = ['unlabelled', ...man.classes];
    const order = [1, 2, 5, 3, 4, 6, 7, 8, 0];
    html += order.map((i) => `<li><span class="sw" style="background:${CLASS_COLORS[i]}"></span>${names[i]}${i && man.hard.includes(names[i]) ? ' <span class="hard">HARD</span>' : ''}<span class="cnt">${n(c.cls[i])}</span></li>`).join('');
  }
  $('legend').innerHTML = html;
}

function renderMap() {
  const P = man.path, xs = P.map((p) => p[0]), ys = P.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const span = Math.max(x1 - x0, y1 - y0, 1), pad = 10, sc = (100 - 2 * pad) / span;
  const ox = pad + ((100 - 2 * pad) - (x1 - x0) * sc) / 2, oy = pad + ((100 - 2 * pad) - (y1 - y0) * sc) / 2;
  const X = (x) => (ox + (x - x0) * sc).toFixed(2), Y = (y) => (100 - (oy + (y - y0) * sc)).toFixed(2);
  const s = man.scans[state.scan];
  $('map').innerHTML = `<polyline class="path" points="${P.map((p) => `${X(p[0])},${Y(p[1])}`).join(' ')}"/>`
    + man.scans.map((t) => `<circle class="pick" cx="${X(t.pos[0])}" cy="${Y(t.pos[1])}" r="1.3"/>`).join('')
    + `<circle class="now-ring" cx="${X(s.pos[0])}" cy="${Y(s.pos[1])}" r="5"/><circle class="now" cx="${X(s.pos[0])}" cy="${Y(s.pos[1])}" r="2.4"/>`;
}

// ---------------------------------------------------------------- controls
const stopAuto = () => { clearInterval(state.ladderTimer); state.ladderTimer = null; $('playLadder').textContent = '▶ Step through the model'; };
function playLadder(from = 0, to = LADDER.length - 1, gap = 1400) {
  stopAuto();
  let i = from;
  setStep(LADDER[i], { animate: false });
  $('playLadder').textContent = '■ Stop';
  state.ladderTimer = setInterval(() => {
    i++;
    if (i > to) { stopAuto(); return; }
    setStep(LADDER[i]);
  }, gap);
}

$('ladder').addEventListener('click', (e) => { const b = e.target.closest('button[data-step]'); if (b) { stopAuto(); setStep(b.dataset.step); } });
$('playLadder').addEventListener('click', () => (state.ladderTimer ? stopAuto() : playLadder()));
$('modes').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-mode]'); if (!b) return;
  state.mode = b.dataset.mode;
  uniforms.uMode.value = { error: 0, overlay: 1, surface: 2 }[state.mode];
  for (const x of $('modes').children) x.setAttribute('aria-checked', String(x === b));
  renderLegend();
});
$('legend').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-show]'); if (!b) return;
  const i = +b.dataset.show, v = uniforms.uShow.value, cur = v.getComponent(i);
  v.setComponent(i, cur > 0.5 ? 0 : 1);
  renderLegend();
});
const go = (k) => showScan(Math.max(0, Math.min(man.scans.length - 1, k)));
$('scan').max = man.scans.length - 1;
$('scan').addEventListener('input', (e) => go(+e.target.value));
$('prev').addEventListener('click', () => { stopWalk(); go(state.scan - 1); });
$('next').addEventListener('click', () => { stopWalk(); go(state.scan + 1); });
const stopWalk = () => { clearInterval(state.walkTimer); state.walkTimer = null; $('walk').textContent = '▶'; $('walk').setAttribute('aria-label', 'Play the walk'); };
$('walk').addEventListener('click', () => {
  if (state.walkTimer) return stopWalk();
  $('walk').textContent = '■'; $('walk').setAttribute('aria-label', 'Stop');
  state.walkTimer = setInterval(() => go((state.scan + 1) % man.scans.length), 2600);
});
addEventListener('keydown', (e) => {
  if (e.target.closest('input, textarea')) return;
  if (e.key === 'Escape') closeAbout();
  if (e.key === 'ArrowRight') { stopWalk(); go(state.scan + 1); }
  if (e.key === 'ArrowLeft') { stopWalk(); go(state.scan - 1); }
});
const about = $('about');
function closeAbout() { about.hidden = true; $('aboutBtn').setAttribute('aria-expanded', 'false'); }
$('aboutBtn').addEventListener('click', () => { about.hidden = false; $('aboutBtn').setAttribute('aria-expanded', 'true'); });
$('aboutClose').addEventListener('click', closeAbout);
about.addEventListener('click', (e) => { if (e.target === about) closeAbout(); });

if (matchMedia('(pointer: coarse)').matches) $('hint').textContent = 'Drag to orbit · pinch to zoom · two fingers to pan';
let hinted = false;
const hideHint = () => { if (!hinted) { hinted = true; $('hint').classList.add('gone'); } };
controls.addEventListener('start', () => { hideHint(); });
setTimeout(hideHint, 7000);

// ---------------------------------------------------------------- loop
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  uniforms.uPR.value = renderer.getPixelRatio();
}
addEventListener('resize', resize);
resize();

renderer.setAnimationLoop((now) => {
  if (state.anim) {
    const t = Math.min(1, (now - state.anim.t0) / state.anim.dur);
    uniforms.uT.value = 1 - Math.pow(1 - t, 3);
    if (t >= 1) state.anim = null;
  }
  controls.update();
  renderer.render(scene, camera);
});

const OPEN = 14; // 4 min 42 s in, standing: the cloud goes from 9.8 cm to 2.5 cm, the closest any scan gets to the bar
await showScan(OPEN, { keepView: false });
$('loading').classList.add('gone');
window.__beamcheck = { state, man, uniforms, camera, controls, renderer };
// open on the generic sensor, then add each effect in turn, once
if (!reduced) setTimeout(() => { if (state.step === 'A' && !state.ladderTimer) playLadder(0, 3, 1300); }, 900);
else setStep('C', { animate: false });
