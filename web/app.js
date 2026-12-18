import { createViewer } from './viewer.js';

const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
const clamp = (x, lo, hi) => Math.max(lo, Math.min(x, hi));
const number = new Intl.NumberFormat('ko-KR');
const fmt = n => number.format(n);
const ms = t => (t * run.dtMs).toFixed(1);
const signed = n => (n > 0 ? '+' : '') + n.toPrecision(4);
const pressed = (button, state) => button.setAttribute('aria-pressed', state);
const mn9Id = '720575940660219265';
const cellTypes = {
  gustatory:'미각 뉴런', unknown_sensory:'미분류 감각 뉴런', central:'중추 뉴런',
  motor:'운동 뉴런', optic_lobes:'시엽 뉴런', visual_projection:'시각 투사 뉴런',
  bilateral:'양측 뉴런', visual_centrifugal:'시각 원심성 뉴런'
};
const transmitters = {ACH:'아세틸콜린', GABA:'GABA', GLUT:'글루탐산', SER:'세로토닌', DA:'도파민', OCT:'옥토파민'};
const layers = {body:false, shell:true, regions:true, fibers:true};
const counters = ['pulses', 'spikes', 'input', 'others', 'mn9', 'active', 'inactive'];
let viewer, fibers, selected, hovered, candidates, trace;
let view = 'anatomy', mode = 'real', rate = '100', task = 'A', step = 4;
let run, learning, runError, learningError, viewerError, requestNumber = 0;
let control, silenceId = null, region = null, regionColors = false, regionPicking = false;
let nodes, byId, bars, highest, tick, spikes, pulses, active, input;
let animation, startTime, startTick;

function choose(attribute, value) {
  for (const item of all('button[data-' + attribute + ']')) pressed(item, item.dataset[attribute] === value);
}

async function getData(path) {
  const response = await fetch(path);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '데이터를 불러올 수 없습니다.');
  return data;
}

async function initialize() {
  try {
    viewer = await createViewer($('network'), {
      onSelect: id => select(id),
      onRegion: name => setRegion(name),
      onHover: hover,
      onViewChange: scale => { $('zoom').textContent = Math.round(scale * 100) + '%'; }
    });
    fibers = new Set(viewer.atlas.fibers.map(f => f.id));
    setupRegions();
    updateLayers();
  } catch (error) {
    viewerError = '3D 뇌 지도를 열 수 없습니다. ' + error.message;
  }
  showView();
}

// Keep a single unmasked trial for comparison, keyed by all four conditions.
function matchesRun(data, params, masked) {
  return data && (data.silenced ?? null) === masked &&
    [...params].every(([key,value]) => String(data[key]) === value);
}
async function trial(params, masked = null) {
  if (!masked && matchesRun(control, params, null)) return control;
  const query = new URLSearchParams(params);
  if (masked) query.set('silence', masked);
  const data = await getData('/api/run?' + query);
  if (!matchesRun(data, params, masked)) throw new Error('요청한 시행 조건이나 차단 대상과 응답이 다릅니다.');
  if (masked) {
    const index = data.nodes.findIndex(node => node.id === masked);
    if (index < 0 || data.edges.some(([from]) => from === index)) throw new Error('출력 차단을 확인할 수 없습니다.');
  }
  return data;
}

function sameInput(a, b) {
  // Each response uses its own node indices, so compare the actual FlyWire IDs.
  return a.packHash === b.packHash && a.ticks === b.ticks && a.dtMs === b.dtMs &&
    a.pulses.length === b.pulses.length && a.pulses.every(([t,i], k) => {
      const [otherTime, j] = b.pulses[k];
      return t === otherTime && a.nodes[i].id === b.nodes[j].id;
    });
}

function updateComparison() {
  $('intervention').hidden = !silenceId;
  $('blocked-id').textContent = silenceId || '';
  $('blocked-neuron').disabled = !run || !viewer;
  $('comparison').hidden = !silenceId || !run;
  $('paired-total').textContent = $('paired-mn9').textContent = '';
  if (!silenceId || !run) return;
  const mn9 = data => data.events.reduce((sum,[,i]) => sum + (data.nodes[i].id === mn9Id), 0);
  const pair = (a,b) => fmt(a) + ' → ' + fmt(b) + '회 (' + (b > a ? '+' : '') + fmt(b - a) + ')';
  $('paired-total').textContent = '총 발화 ' + pair(control.events.length, run.events.length);
  $('paired-mn9').textContent = 'MN9 ' + pair(mn9(control), mn9(run));
}

async function loadRun() {
  const request = ++requestNumber;
  const masked = silenceId;
  run = runError = null;
  stop();
  for (const id of [...counters, 'time']) $(id).textContent = '—';
  $('provenance').textContent = '시행을 계산하는 중입니다.';
  $('bin').hidden = true;
  if (view === 'activity') showView();
  const params = new URLSearchParams({
    mode, rate:$('rate').value, seed:$('seed').value, shuffle:mode === 'shuffled' ? $('shuffle').value : 0
  });
  try {
    const [baseline, intervention] = await Promise.all([
      trial(params), masked ? trial(params, masked) : null
    ]);
    if (request !== requestNumber) return;
    if (masked && !sameInput(baseline, intervention)) throw new Error('대조 시행과 차단 시행의 연결망 또는 자극이 다릅니다.');
    control = baseline;
    run = intervention || baseline;
    prepare();
  } catch (error) {
    if (request !== requestNumber) return;
    run = null;
    runError = '시행을 불러올 수 없습니다. ' + error.message;
    $('provenance').textContent = runError;
  }
  if (view === 'activity') {
    showView();
    if (masked && run && viewer) select(masked);
  }
}

async function loadLearning() {
  learningError = null;
  showView();
  try {
    learning = await getData('/api/learning');
    $('feature-count').textContent = fmt(learning.ids.length);
    $('steps').replaceChildren();
    learning.steps.forEach((n, i) => {
      const button = document.createElement('button');
      button.textContent = n + '회';
      button.dataset.step = i;
      button.onclick = () => { step = i; updateLearning(); };
      $('steps').append(button);
    });
  } catch (error) {
    learningError = '학습 기록을 불러올 수 없습니다. ' + error.message;
  }
  if (view === 'learning') showView();
}

function showView() {
  select(null);
  if (viewer && view === 'activity' && run &&
      (!viewer.atlas.packHashes?.includes(run.packHash) || run.nodes.some(n => !viewer.hasId(n.id)))) {
    control = run = null;
    runError = '이 시행의 연결망과 3D 지도가 일치하지 않습니다.';
  }
  if (viewer && view === 'learning' && learning && learning.ids.some(id => !viewer.hasId(id))) {
    learning = null;
    learningError = '학습 기록의 뉴런을 3D 지도에서 찾을 수 없습니다.';
  }
  const ready = viewer && (view === 'activity' ? run : view === 'learning' ? learning : true);
  const error = viewerError || (view === 'activity' ? runError : view === 'learning' ? learningError : null);
  $('message').hidden = !!ready;
  $('network').style.visibility = ready ? 'visible' : 'hidden';
  $('search').disabled = !ready;
  if (view === 'activity') updateComparison();
  for (const id of ['play', 'rewind', 'seek', 'find-mn9']) $(id).disabled = !run || !viewer;
  if (!ready) {
    $('message').firstElementChild.hidden = !!error;
    $('retry').hidden = !error;
    $('status').textContent = error || (!viewer ? '뇌 지도를 불러오는 중…'
      : view === 'activity' ? '신경망을 계산하는 중…' : '학습 기록을 불러오는 중…');
    if (view === 'activity') drawChart();
    return;
  }
  if (view === 'activity') {
    viewer.setRun(run);
    candidates = [...byId.keys()];
  } else if (view === 'learning') {
    candidates = learning.ids;
    updateLearning();
  } else {
    candidates = [...fibers];
  }
  viewer.setMode(view);
  if (view === 'activity') seek(tick);
}

$('retry').onclick = () => {
  if (viewerError) location.reload();
  else if (view === 'activity') loadRun();
  else loadLearning();
};

let requestedLearning = false;
for (const button of all('nav button')) {
  button.onclick = () => {
    if (view === button.dataset.view) return;
    stop();
    view = document.body.dataset.view = button.dataset.view;
    choose('view', view);
    if (regionPicking) setPicking(false);
    if (view !== 'anatomy' && layers.body) {
      layers.body = false;
      updateLayers();
    }
    if (view === 'learning' && !requestedLearning) {
      requestedLearning = true;
      loadLearning();
    } else showView();
  };
}
for (const button of all('[data-mode]')) {
  button.onclick = () => {
    if (mode === button.dataset.mode) return;
    mode = button.dataset.mode;
    choose('mode', mode);
    $('rate').disabled = mode === 'none';
    $('rate').value = mode === 'none' ? '0' : rate;
    $('shuffle-label').hidden = mode !== 'shuffled';
    loadRun();
  };
}
for (let i = 0; i < 30; i++) $('seed').add(new Option(i, i));
for (let i = 0; i < 5; i++) $('shuffle').add(new Option(i, i));
$('rate').onchange = () => { rate = $('rate').value; loadRun(); };
$('seed').onchange = $('shuffle').onchange = loadRun;

function blockOutput(id) {
  silenceId = id;
  loadRun();
}
$('silence').onclick = () => blockOutput(selected === silenceId ? null : selected);
$('unblock').onclick = () => blockOutput(null);
$('blocked-neuron').onclick = () => select(silenceId, true);

function setupRegions() {
  for (const {name} of viewer.atlas.regions) {
    const button = document.createElement('button');
    button.dataset.region = name;
    button.style.setProperty('--color', viewer.regionColors[name]);
    button.append(document.createElement('i'), name);
    pressed(button, false);
    button.onclick = () => {
      setRegion(name);
      $('region-list').hidePopover();
    };
    $('region-grid').append(button);
  }
  $('region-title').textContent = '뇌 영역 ' + viewer.atlas.regions.length + '개';
  $('regions').disabled = false;
}

function enableRegions() {
  if (layers.regions) return;
  layers.regions = true;
  updateLayers();
}

function setRegion(name) {
  if (name) {
    enableRegions();
    select(null);
  }
  region = name;
  viewer.setRegion(name);
  choose('region', name);
  pressed($('gng'), name === 'GNG');
  $('region-name').textContent = name ? '영역 · ' + name : '영역';
  $('region-key').hidden = !name;
  $('regions').setAttribute('aria-label', name ? '뇌 영역 선택 · ' + name : '뇌 영역 선택');
}
function colorRegions(value) {
  if (value) enableRegions();
  regionColors = value;
  viewer.setRegionColors(value);
  pressed($('region-colors'), value);
  $('region-grid').classList.toggle('multicolor', value);
}
function setPicking(value) {
  if (value) {
    enableRegions();
    select(null);
  }
  regionPicking = value;
  viewer.setRegionPicking(value);
  pressed($('region-pick'), value);
  $('stop-picking').hidden = !value;
}
function resetRegions() {
  setPicking(false);
  setRegion(null);
  colorRegions(false);
}

$('region-list').onbeforetoggle = e => {
  if (e.newState !== 'open') return;
  const bottom = $('regions').getBoundingClientRect().bottom;
  $('region-list').style.setProperty('--top', Math.max(8, bottom + 7) + 'px');
};
$('gng').onclick = () => { setRegion('GNG'); $('region-list').hidePopover(); };
$('region-colors').onclick = () => colorRegions(!regionColors);
$('region-pick').onclick = () => { setPicking(!regionPicking); $('region-list').hidePopover(); };
$('stop-picking').onclick = () => setPicking(false);
$('reset-region').onclick = () => { resetRegions(); $('region-list').hidePopover(); };

function updateLayers() {
  for (const button of all('[data-layer]')) pressed(button, layers[button.dataset.layer]);
  pressed($('brain'), !layers.body);
  pressed($('body'), layers.body);
  if (!viewer) return;
  viewer.setLayers({...layers});
  const {ids, regions} = viewer.atlas;
  $('scope').textContent = layers.body ? '별도 표본 · 뇌 위치 근사 정렬'
    : '뉴런 참조점 ' + fmt(ids.length) + ' · 골격 ' + fmt(fibers.size) + ' · 뇌 영역 ' + fmt(regions.length);
}

for (const button of all('[data-layer]')) {
  button.onclick = () => {
    const key = button.dataset.layer;
    layers[key] = !layers[key];
    if (viewer && key === 'regions' && !layers.regions) resetRegions();
    updateLayers();
  };
}
$('body').onclick = () => { layers.body = true; updateLayers(); };
$('brain').onclick = () => { layers.body = false; updateLayers(); };
$('plus').onclick = () => viewer?.zoomBy(1.25);
$('minus').onclick = () => viewer?.zoomBy(.8);
$('fit').onclick = () => viewer?.reset();

function updateLearning() {
  choose('task', task);
  choose('step', String(step));
  $('classes').textContent = task === 'A' ? '양수 150·200 Hz　음수 50·100 Hz' : '양수 100·150 Hz　음수 50·200 Hz';
  if (!learning || !viewer) return;
  viewer.setLearning(learning, task, step);
  const weights = learning[task][step];
  $('positive').textContent = weights.filter(w => w > 0).length;
  $('negative').textContent = weights.filter(w => w < 0).length;
  $('train-count').textContent = '빈도별 ' + learning.steps[step] / 4 + '회 · 총 ' + learning.steps[step] + '회';
  inspect();
}
for (const button of all('[data-task]')) {
  button.onclick = () => { task = button.dataset.task; updateLearning(); };
}

// Index each trial independently. Keep the recorded spikes separate from external input.
function prepare() {
  nodes = run.nodes.map((n,index) => ({
    ...n, index, incoming:new Map(), outgoing:0, first:null, count:0, pulses:0
  }));
  byId = new Map(nodes.map(n => [n.id,n]));
  for (const [src,dst,weight] of run.edges) {
    const incoming = nodes[dst].incoming;
    incoming.set(src, (incoming.get(src) || 0) + weight);
    nodes[src].outgoing++;
  }
  const binSize = Math.round(5 / run.dtMs);
  bars = Array.from({length:Math.ceil(run.ticks / binSize)}, () => [0,0]);
  for (const [t,i] of run.events) {
    const node = nodes[i];
    node.first ??= t;
    bars[Math.floor(t / binSize)][node.role === 'sugar' ? 0 : 1]++;
  }
  highest = Math.max(1, ...bars.map(([s,o]) => s + o));
  $('provenance').textContent = [
    run.dataset, '전체 뉴런 ' + fmt(run.totalNeurons) + '개 · 선택 가능 ' + fmt(nodes.length) + '개',
    '선택 가능한 뉴런 사이의 연결 ' + fmt(run.edges.length) + '개',
    run.silenced ? '출력 차단 ' + run.silenced : '출력 차단 없음',
    'SHA-256 ' + run.packHash
  ].join('\n');
  $('seek').max = run.ticks;
  tick = run.ticks;
  resetCounts();
}

function resetCounts() {
  spikes = pulses = active = input = 0;
  for (const n of nodes) n.count = n.pulses = 0;
}

// tick is elapsed time. Events exactly at this tick have not happened yet.
function seek(target) {
  if (!run || view !== 'activity') return;
  if (target < tick) resetCounts();
  tick = clamp(Math.floor(target), 0, run.ticks);
  while (spikes < run.events.length && run.events[spikes][0] < tick) {
    const n = nodes[run.events[spikes++][1]];
    if (n.count++ === 0) active++;
    if (n.role === 'sugar') input++;
  }
  while (pulses < run.pulses.length && run.pulses[pulses][0] < tick) {
    nodes[run.pulses[pulses++][1]].pulses++;
  }
  const totals = {spikes, pulses, input, others:spikes - input, mn9:byId.get(mn9Id).count, active, inactive:run.totalNeurons - active};
  for (const id of counters) {
    const value = fmt(totals[id]);
    if ($(id).textContent !== value) $(id).textContent = value;
  }
  $('seek').value = tick;
  $('seek').setAttribute('aria-valuetext', ms(tick) + ' ms');
  $('time').textContent = ms(tick);
  viewer.seek(tick);
  inspect();
  drawChart();
}

function playState(playing) {
  const label = playing ? '일시 정지' : '재생';
  $('play').setAttribute('aria-label', label);
  $('play').title = label + ' (Space)';
  $('play').querySelector('use').setAttribute('href', playing ? '#i-pause' : '#i-play');
}
function stop() {
  cancelAnimationFrame(animation);
  animation = null;
  playState(false);
}
function advance(now) {
  const t = startTick + Math.max(0,now - startTime) * Number($('speed').value) / run.dtMs;
  if (t >= run.ticks && $('repeat').getAttribute('aria-pressed') === 'true') {
    startTick = t % run.ticks;
    startTime = now;
    seek(startTick);
  } else {
    seek(t);
    if (tick === run.ticks) return stop();
  }
  animation = requestAnimationFrame(advance);
}
function toggle() {
  if (!run || !viewer || view !== 'activity') return;
  if (animation != null) return stop();
  if (tick === run.ticks) seek(0);
  startTick = tick;
  startTime = performance.now();
  playState(true);
  animation = requestAnimationFrame(advance);
}
$('play').onclick = toggle;
$('rewind').onclick = () => { stop(); seek(0); };
$('repeat').onclick = () => pressed($('repeat'), $('repeat').getAttribute('aria-pressed') !== 'true');
$('seek').oninput = () => { stop(); seek(Number($('seek').value)); };
$('speed').onchange = () => { startTime = performance.now(); startTick = tick; };

function plot(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(w * dpr), height = Math.round(h * dpr);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const c = canvas.getContext('2d');
  c.setTransform(dpr,0,0,dpr,0,0);
  c.clearRect(0,0,w,h);
  return {c,w,h};
}
function drawChart() {
  if (view !== 'activity') return;
  const {c,w,h} = plot($('chart'));
  if (!run || !w) return;
  const step = w/bars.length, x = clamp(w*tick/run.ticks, 1, w-1);
  c.fillStyle = '#454545';
  c.fillRect(0,h-1,w,1);
  for (let i=1;i<5;i++) c.fillRect(i*w/5,6,1,h-6);
  bars.forEach(([sugar,other],i) => {
    const a = sugar*(h-7)/highest, b = other*(h-7)/highest;
    c.globalAlpha = i*step < x ? .93 : .27;
    c.fillStyle = '#fff';
    c.fillRect(i*step,h-b,step*.7,b);
    c.fillStyle = '#ffdc00';
    c.fillRect(i*step,h-a-b,step*.7,a);
  });
  c.globalAlpha = 1;
  c.fillStyle = '#fff';
  c.fillRect(x-.8,1,1.6,h);
  c.beginPath();
  c.arc(clamp(x,4,w-4),4,3.5,0,Math.PI*2);
  c.fill();
}
$('seek').onpointermove = e => {
  if (!run) return;
  const rect = $('chart').getBoundingClientRect();
  const x = e.clientX-rect.left;
  const i = clamp(Math.floor(x/rect.width*bars.length),0,bars.length-1);
  const [s,o] = bars[i];
  const hint = $('bin');
  hint.hidden = false;
  hint.textContent = i*5+'–'+(i+1)*5+' ms · 입력 '+s+'회 / 그 외 '+o+'회';
  hint.style.left = clamp(x-hint.offsetWidth/2,0,rect.width-hint.offsetWidth)+'px';
};
$('seek').onpointerleave = () => $('bin').hidden = true;
$('seek').onpointerup = e => { if (e.pointerType !== 'mouse') $('bin').hidden = true; };
new ResizeObserver(drawChart).observe($('chart'));

// Replay just the selected cell. Follow engine_fused's operation order, but use
// recorded spikes for resets so rounding cannot shift the observed spike train.
function reconstruct(node) {
  const {ticks, lif} = run;
  const arrivals = new Int32Array(ticks);
  const resets = new Uint8Array(ticks);
  const drive = new Uint8Array(ticks);
  for (const [t,i] of run.events) {
    if (i === node.index) resets[t] = 1;
    const contact = node.incoming.get(i);
    const at = t + lif.delayTicks;
    if (contact && at < ticks) arrivals[at] += contact;
  }
  for (const [t,i] of run.pulses) if (i === node.index) drive[t] = 1;
  const potential = new Float32Array(ticks + 1);
  const reload = node.role === 'sugar' && run.mode !== 'none' ? 0 : lif.refractoryTicks;
  const f = Math.fround;
  let v = potential[0] = lif.rest, g = 0, refractory = 0;
  for (let t = 0; t < ticks; t++) {
    refractory = Math.max(0, refractory - 1);
    if (!refractory) {
      v = f(lif.v0Term + f(f(g * lif.coupleG) + f(v * lif.decayV)));
      g = f(f(g * lif.decayG) + f(arrivals[t] * lif.wSyn));
      if (drive[t]) v = f(v + lif.wExt);
    }
    if (resets[t]) {
      v = lif.rest;
      g = 0;
      refractory = reload;
    }
    potential[t+1] = v;
  }
  return potential;
}

function drawTrace() {
  if (!trace) return;
  const {w,h,c} = plot($('trace'));
  const span = Math.round(100 / run.dtMs);
  const start = Math.max(0, tick - span);
  const {rest, threshold} = run.lif;
  let lo = rest, hi = threshold;
  for (let t = start; t <= tick; t++) {
    lo = Math.min(lo, trace[t]);
    hi = Math.max(hi, trace[t]);
  }
  const y = v => 4 + (hi - v) * (h - 8) / (hi - lo);
  c.fillStyle = '#383838';
  c.fillRect(0,y(rest),w,1);
  c.fillStyle = '#929292';
  for (let x = 0; x < w; x += 5) c.fillRect(x,y(threshold),3,1);
  c.beginPath();
  for (let t = start; t <= tick; t++) c.lineTo((t - start) * w / span, y(trace[t]));
  c.strokeStyle = '#fff';
  c.lineWidth = 1.2;
  c.stroke();
  $('potential').textContent = trace[tick].toFixed(2) + ' mV';
  $('window').textContent = ms(start) + '–' + ms(tick) + ' ms';
  $('threshold').textContent = '역치 ' + threshold + ' mV';
}
new ResizeObserver(drawTrace).observe($('trace'));

function nameOf(id) {
  if (id === mn9Id) return 'MN9';
  if (byId?.get(id)?.role === 'sugar') return '당 수용 뉴런';
  const name = viewer.atlas.cells?.[id]?.name;
  return cellTypes[name] || name || '뉴런';
}

function describe(id) {
  if (view === 'activity') return '발화 ' + fmt(byId.get(id).count) + '회';
  if (view === 'learning') return '계수 ' + signed(learning[task][step][learning.ids.indexOf(id)]);
  return id;
}

function hover(id,x,y) {
  const tip = $('hover');
  hovered = id === selected ? null : id;
  tip.hidden = !hovered;
  if (!hovered) return;
  tip.textContent = nameOf(id) + ' · ' + describe(id);
  tip.style.left = clamp(x+16,8,innerWidth-tip.offsetWidth-8)+'px';
  tip.style.top = clamp(y-42,8,innerHeight-tip.offsetHeight-8)+'px';
}

function inspect() {
  if (hovered) $('hover').textContent = nameOf(hovered) + ' · ' + describe(hovered);
  if (!selected) return;
  if (view === 'activity') {
    const n = byId.get(selected);
    $('detail').textContent = (n.role === 'sugar' ? '펄스 '+fmt(n.pulses)+'회 · ' : '') +
      (n.count ? '발화 '+fmt(n.count)+'회 · 최초 '+ms(n.first)+' ms' : '미발화');
    $('adjacent').textContent = '표시 뉴런 중 입력 ' + fmt(n.incoming.size) + '개 · 출력 ' + fmt(n.outgoing) + '개';
    drawTrace();
  } else if (view === 'learning') {
    const i = learning.ids.indexOf(selected);
    $('detail').textContent = '계수 A ' + signed(learning.A[step][i]) + '　B ' + signed(learning.B[step][i]);
    $('adjacent').textContent = '훈련 80회 발화 수 · 평균 ' + learning.mean[i].toFixed(2) + ' · 표준편차 ' + learning.std[i].toFixed(2);
  }
}

function select(id, focus = false) {
  if (id && regionPicking) setPicking(false);
  selected = id;
  trace = null;
  hover(null);
  viewer?.select(id);
  $('inspector').hidden = !id;
  if (!id) {
    for (const field of ['role', 'node-id', 'cell', 'detail', 'adjacent', 'potential']) $(field).textContent = '';
    $('voltage').hidden = true;
    return;
  }
  $('inspector').scrollTop = 0;
  if (focus) viewer.focus(id);
  const cell = viewer.atlas.cells?.[id];
  $('role').textContent = nameOf(id);
  $('node-id').textContent = id;
  $('cell').textContent = [
    fibers.has(id) ? '골격 표본' : '참조점',
    cell?.nt ? '예측 전달물질 ' + (transmitters[cell.nt] || cell.nt) : ''
  ].filter(Boolean).join(' · ');
  $('detail').textContent = $('adjacent').textContent = '';
  if (view === 'activity') {
    $('silence').textContent = silenceId === id ? '출력 차단 해제' : silenceId ? '차단 대상 변경' : '출력 차단';
    if (run.lif) trace = reconstruct(byId.get(id));
  }
  $('voltage').hidden = !trace;
  inspect();
}
$('focus').onclick = () => viewer.focus(selected);
$('clear').onclick = () => select(null);
$('find-mn9').onclick = () => select(mn9Id, true);

function search() {
  const query = $('query').value.trim().toLowerCase();
  const matches = candidates.filter(id => id.includes(query) || nameOf(id).toLowerCase().includes(query)
    || viewer.atlas.cells?.[id]?.name?.toLowerCase().includes(query));
  const scope = {anatomy:'골격 표본', activity:'시행 뉴런', learning:'출력층 입력'};
  const first = matches.indexOf(mn9Id);
  if (first > 0) matches.unshift(...matches.splice(first,1));
  $('matches').textContent = !matches.length ? '현재 모드에서 일치하는 뉴런이 없습니다.'
    : scope[view] + ' · ' + fmt(matches.length) + '개' + (matches.length > 50 ? ' 중 50개 표시' : '');
  const results = $('results');
  results.replaceChildren();
  for (const id of matches.slice(0,50)) {
    const button = document.createElement('button');
    const label = document.createElement('strong');
    label.textContent = nameOf(id);
    const code = document.createElement('span');
    code.textContent = id;
    button.append(label, code);
    button.onclick = () => {
      $('finder').close();
      select(id, true);
    };
    results.append(button);
  }
  results.scrollTop = 0;
}

$('search').onclick = () => {
  $('query').value = '';
  search();
  $('finder').showModal();
};
$('query').oninput = search;
$('query').onkeydown = e => {
  if (e.isComposing) return;
  const first = $('results').firstElementChild;
  if (e.key === 'Enter') { e.preventDefault(); first?.click(); }
  if (e.key === 'ArrowDown') { e.preventDefault(); first?.focus(); }
};
$('results').onkeydown = e => {
  const button = e.target.closest('button');
  if (e.key === 'ArrowDown') {
    e.preventDefault();
    button.nextElementSibling?.focus();
  }
  if (e.key === 'ArrowUp') {
    e.preventDefault();
    (button.previousElementSibling || $('query')).focus();
  }
};
$('help').onclick = () => $('guide').showModal();
for (const dialog of all('dialog')) {
  dialog.onclick = e => {
    const b = dialog.getBoundingClientRect();
    if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) dialog.close();
  };
}
document.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || $('guide').open || $('finder').open ||
      document.querySelector(':popover-open') || e.target.matches('input,select')) return;
  if (e.key === 'Escape') {
    if (regionPicking) setPicking(false);
    else if (selected) select(null);
    else if (region && view === 'anatomy') setRegion(null);
  }
  if (e.key === '/') { e.preventDefault(); $('search').click(); }
  if (e.key === '0') viewer?.reset();
  if (e.key === '+' || e.key === '=') viewer?.zoomBy(1.25);
  if (e.key === '-') viewer?.zoomBy(.8);
  if (e.code === 'Space' && e.target === document.body && view === 'activity') {
    e.preventDefault();
    if (!e.repeat) toggle();
  }
});

initialize();
loadRun();
