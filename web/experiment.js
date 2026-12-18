'use strict';

const $ = id => document.getElementById(id);
const FINAL = 3; // Last training step, before either restoration.
const pct = n => (n * 100).toFixed(1) + '%';
const signed = (n, digits = 1) => {
  const magnitude = Math.abs(n).toFixed(digits);
  return (Number(magnitude) === 0 ? '' : n < 0 ? '−' : '+') + magnitude;
};
const pp = n => signed(n * 100) + '%p';
const integer = n => n.toLocaleString('ko-KR');
const weight = n => (n > 0 ? '+' : '') + n;
const maybe = (n, format) => n == null ? '—' : format(n);
const neuronClasses = {central:'중추 뉴런', motor:'운동 뉴런', unknown_sensory:'미분류 감각 뉴런'};
const neuronName = name => neuronClasses[name] ?? name;
function pairChange(before,after,pairs) {
  return before == null || after == null ? '—' : before+'/'+pairs+' → '+after+'/'+pairs;
}

let data, task;
let neuronIds, selectedId, manualId;
let stage = FINAL;
let metric = 'accuracy';

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function svg(tag, attrs, text) {
  const e = document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
  if (text != null) e.textContent = text;
  return e;
}
function press(b, state) {
  b.setAttribute('aria-pressed',String(state));
}
function button(text, onclick, label) {
  const b = el('button',text);
  b.onclick = onclick;
  if (label) b.setAttribute('aria-label',label);
  return b;
}
function describe(id, rows) {
  $(id).replaceChildren(...rows.map(([label,value]) => {
    const row = el('div');
    row.append(el('dt',label),el('dd',value));
    return row;
  }));
}
function formatScore(v) {
  return metric === 'accuracy' ? pct(v) : v.toFixed(2);
}

function init() {
  $('version').textContent = 'FlyWire ' + data.version;
  describe('sample', [
    ['시행 길이', data.durationMs + ' ms'], ['훈련 자극', integer(data.trainPairs) + '쌍'],
    ['평가 자극', integer(data.testPairs) + '쌍']
  ]);
  const fitPairs = data.fitPairs ?? data.trainPairs/2;
  $('method').textContent = '과제마다 '+fitPairs+'쌍으로 판별기를 맞추고, 별도 '+(data.trainPairs-fitPairs)+
    '쌍으로 회로 가중치를 조정했습니다. 다음 과제로 넘어갈 때마다 이전 과제별로 훈련 자극 두 쌍씩을 다시 넣었습니다. 여섯 단계의 정확도는 같은 판별기를 고정한 채 훈련에 쓰지 않은 '+
    data.testPairs+'쌍을 평가한 평균입니다.';
  describeRollback();
  for (const t of data.tasks) {
    const b = button(t.title,() => chooseTask(t));
    b.dataset.task = t.key;
    b.prepend(el('i',null,'dot'));
    $('tasks').append(b);
    $('cell-task').add(new Option(t.title,t.key));
    $('confirm-task').add(new Option(t.title,t.key));
    $('lookup-task').add(new Option(t.title,t.key));
    const row = el('div',null,'score-row');
    row.dataset.task = t.key;
    const key = button(null,() => chooseTask(t),t.title + ' 선택');
    key.append(el('i',null,'dot'));
    row.append(key);
    data.stages.forEach((_,i) => row.append(button(null,() => {
      stage = i;
      chooseTask(t);
    })));
    $('scores').append(row);
  }
  const tr = el('tr');
  tr.append(el('th','출발 ID → 도착 ID'));
  data.stages.forEach((name,i) => {
    $('stages').append(button(name,() => chooseStage(i)));
    const th = el('th');
    th.append(button(name,() => chooseStage(i)),el('small',integer(data.changed[i])+'개'));
    tr.append(th);
  });
  $('edge-head').append(tr);
  const match = value => maybe(value,ok => ok ? '일치' : '불일치');
  $('restoration').textContent = '발화 기록 비교 · 부분 복원 '+match(data.partialRestored)+' · 전체 복원 '+match(data.restored);
  $('filter').oninput = showWeights;
  for (const id of ['confirm-task','cell-task','lookup-task']) {
    $(id).onchange = e => chooseTask(data.tasks.find(t => t.key === e.target.value));
  }
  if (data.neurons) initLookup();
  document.querySelectorAll('[data-metric]').forEach(b => {
    b.onclick = () => {
      metric = b.dataset.metric;
      showComparison();
    };
  });
  chooseTask(data.tasks[0]);
  new ResizeObserver(drawPlot).observe($('plot'));
}

function describeRollback() {
  const equal = (a,b) => data.weights.every(w => w.values[a] === w.values[b]);
  let last = FINAL;
  while (last > 0 && equal(last,last-1)) last--;
  const notes = ['3D 탐색기의 1초 고정 회로와 별도로 '+data.durationMs+' ms 동안 시뮬레이션했습니다. 판별에 쓰는 뉴런으로 들어가는 연결만 조정했습니다.'];
  if (last < FINAL) notes.push(data.stages.slice(last+1,FINAL+1).join('과 ')+' 단계에서는 가중치가 바뀌지 않았습니다.');
  notes.push('두 복원 단계에서는 회로를 되돌려 다시 실행한 뒤 이전 발화 기록과 대조했습니다.');
  $('circuit-note').textContent = notes.join(' ');
  if (last && equal(FINAL+1,last-1)) {
    $('rollback').textContent = '부분 복원에서는 '+data.stages[last]+'의 변경만 취소해 '+data.stages[last-1]+' 단계와 같은 가중치로 돌아갔습니다.';
  }
}

function chooseTask(next) {
  if (next !== task) {
    task = next;
    $('task-name').textContent = task.title;
    $('task-name').dataset.task = task.key;
    $('description').textContent = task.description;
    $('positive').textContent = task.positive;
    $('negative').textContent = task.negative;
    $('control-name').textContent = task.title;
    const c = task.controls;
    describe('controls',[
      ['비입력 뉴런 총발화',pct(c.total)],['12구간별 총발화',pct(c.time)],
      ['뉴런별 구간 발화',pct(c.cellsTime)],['재배선 회로',maybe(c.shuffle,pct)]
    ]);
    $('shuffle-note').textContent = '재배선 시드 0의 비입력 뉴런이 평가 중 총 '+maybe(c.shuffleSpikes,integer)+
      '회 발화했습니다. '+(c.shuffle == null ? '판별에 쓸 뉴런이 없어 정확도를 계산하지 않았습니다.' :
        '재배선 판별기는 이 중 뉴런 '+maybe(c.shuffleCells,integer)+'개를 읽었습니다.');
    const accuracy = task.accuracy;
    describe('change',[
      ['원본 → 최종 학습',pct(accuracy[0])+' → '+pct(accuracy[FINAL])],
      ['정확도 차이',pp(accuracy[FINAL]-accuracy[0])],
      ['95% 신뢰구간',task.ci.map(pp).join(' ~ ')]
    ]);
    $('cell-task').value = task.key;
    showCells();
    showConfirmation();
  }
  chooseStage(stage);
}
function chooseStage(i) {
  stage = i;
  $('current-stage').textContent = data.stages[i] + ' · 평가 정확도';
  $('current-score').textContent = pct(task.accuracy[i]);
  $('current-margin').textContent = '판별 여유 ' + task.margin[i].toFixed(3);
  showComparison();
  showWeights();
}

function showComparison() {
  for (const b of document.querySelectorAll('[data-metric]')) press(b,b.dataset.metric === metric);
  for (const b of $('tasks').children) press(b,b.dataset.task === task.key);
  data.stages.forEach((name,i) => press($('stages').children[i],i === stage));
  data.tasks.forEach((t,j) => {
    const row = $('scores').children[j];
    row.classList.toggle('active', t === task);
    press(row.firstChild,t === task);
    t[metric].forEach((v,i) => {
      const b = row.children[i+1];
      b.textContent = formatScore(v);
      b.classList.toggle('chosen',i === stage);
      b.setAttribute('aria-label',t.title+' · '+data.stages[i]+' · '+b.textContent);
      press(b,t === task && i === stage);
    });
  });
  $('metric-note').textContent = metric === 'accuracy'
    ? '과제별 판별기를 고정한 평가 평균입니다. 색은 과제, 점선은 무작위 판별 기준 50%입니다.'
    : '정답 부호와 판별 점수를 곱한 값의 평균입니다. 클수록 정답 쪽으로 더 멀리 판별합니다. 점선은 0입니다.';
  drawPlot();
}

function drawPlot() {
  const graph = $('plot');
  const width = graph.clientWidth, height = graph.clientHeight;
  if (!width || !height || !task) return;
  const axis = parseFloat(getComputedStyle(graph).getPropertyValue('--axis'));
  const column = (width-axis) / data.stages.length;
  const x = i => axis + column*(i+.5);
  const values = data.tasks.flatMap(t => t[metric]);
  const accuracy = metric === 'accuracy';
  const ref = accuracy ? .5 : 0;
  const low = Math.min(ref,...values), high = Math.max(ref,...values);
  const step = accuracy ? .125 : Math.pow(10,Math.floor(Math.log10((high-low)/4 || .1)));
  const min = Math.floor(low/step)*step;
  const max = Math.max(min+step,Math.ceil(high/step)*step);
  const y = v => 15 + (height-26)*(max-v)/(max-min);
  const lines = Math.max(1,Math.round((max-min)/step));
  const stride = Math.ceil(lines/5);
  const ticks = new Set([min,max,ref]);
  for (let i=stride;i<=lines-stride;i+=stride) {
    const value = min+i*step;
    if (Math.abs(y(value)-y(ref)) > 20) ticks.add(value);
  }
  graph.replaceChildren(svg('rect',{x:axis+column*stage,y:0,width:column,height,class:'highlight'}));
  for (const v of ticks) {
    const base = v === ref;
    if (!base && Math.abs(y(v)-y(ref)) < 15) continue;
    const value = accuracy ? (v*100)+'%' : Number(v.toPrecision(3)).toString();
    graph.append(svg('line',{x1:axis,x2:width,y1:y(v),y2:y(v),class:base?'reference':'gridline'}));
    graph.append(svg('text',{x:axis-5,y:y(v)+3,'text-anchor':'end',class:'axis'},value));
  }
  const points = t => t[metric].map((v,i) => x(i)+','+y(v)).join(' ');
  const bottom = y(min);
  graph.append(svg('polygon',{
    points:x(0)+','+bottom+' '+points(task)+' '+x(data.stages.length-1)+','+bottom,
    'data-task':task.key,class:'area'
  }));
  for (const t of [...data.tasks.filter(t=>t!==task),task]) {
    const group = svg('g',{'data-task':t.key});
    const active = task === t ? ' active' : '';
    group.append(svg('polyline',{class:'series'+active,points:points(t)}));
    t[metric].forEach((v,i) => {
      group.append(svg('circle',{cx:x(i),cy:y(v),r:t === task && stage === i ? 6.5 : 3.8,class:'mark'+active}));
    });
    graph.append(group);
  }
  data.stages.forEach((name,i) => {
    const hit = svg('rect',{x:axis+i*column,y:0,width:column,height,class:'zone'});
    hit.append(svg('title',{},name+' · '+data.tasks.map(t=>t.title+' '+formatScore(t[metric][i])).join(' / ')));
    hit.onclick = () => chooseStage(i);
    graph.append(hit);
  });
}

function showCells() {
  const list = $('cells');
  list.replaceChildren();
  list.dataset.task = task.key;
  $('cell-scroll').scrollTop = 0;
  $('cell-scroll').scrollLeft = 0;
  $('response').dataset.task = task.key;
  const ordered = [...task.cells].sort((a,b)=>Number(b.blocked != null)-Number(a.blocked != null));
  for (const n of ordered) {
    const row = el('tr');
    const th = el('th');
    th.scope = 'row';
    const b = button(neuronName(n.name) || '뉴런',() => showCell(n));
    b.append(el('code',n.id));
    th.append(b);
    row.dataset.id = n.id;
    row.onclick = e => { if (!b.contains(e.target)) showCell(n); };
    row.append(th,
      el('td',signed(n.coef,3)),el('td',pp(n.drop)),
      el('td',maybe(n.blocked,pct)),el('td',maybe(n.mn9Delta,v=>signed(v,2)+'회')));
    list.append(row);
  }
  showCell(ordered[0],true);
}

function showCell(n, taskChanged = false) {
  if (neuronIds) {
    selectedId = n?.id;
    $('lookup-task').value = task.key;
    $('use-selected').hidden = !selectedId;
    if (!taskChanged) manualId = null;
    showNeuron(manualId ?? selectedId ?? '');
  }
  for (const tr of $('cells').rows) {
    const selected = tr.dataset.id === n?.id;
    tr.classList.toggle('active',selected);
    press(tr.querySelector('button'),selected);
  }
  $('cell-name').textContent = n ? (neuronName(n.name) || '뉴런') : '선택된 판별 뉴런 없음';
  $('cell-id').textContent = n?.id ?? '';
  $('response').replaceChildren();
  $('block').replaceChildren();
  if (!n) return;
  const limit = Math.max(.01,...n.base,...n.final);
  [task.positive,task.negative].forEach((label,i) => {
    const head = el('div', (i === 0 ? '+ ' : '− ')+label,'response-head');
    head.append(el('span','최종 발화 확률 '+pct(n.rate[i])));
    $('response').append(head);
    for (const [key,title] of [['base','원본'],['final','최종 학습']]) {
      const val = n[key][i];
      const bar = el('div',title,'response-bar '+key);
      const track = svg('svg',{'aria-hidden':true});
      track.append(svg('rect',{x:0,y:0,height:'100%',width:(100*val/limit)+'%'}));
      bar.append(track,el('b',val.toFixed(2)+'회'));
      $('response').append(bar);
    }
  });
  $('response').append(el('p','막대는 시행당 평균 발화 수를 나타냅니다. 발화 확률은 한 번 이상 발화한 시행의 비율입니다.','note'));
  const acc = task.accuracy[FINAL];
  describe('block', [
    ['최종 학습 정확도',pct(acc)],['계수 제거 후',pct(acc-n.drop)],
    ['출력 차단 후',maybe(n.blocked,pct)],['차단 후 − 최종 학습',maybe(n.blocked,b=>pp(b-acc))],
    ['+ 점수가 높은 쌍',pairChange(task.pairWins,n.pairWins,data.testPairs)]
  ]);
}

function showConfirmation() {
  const repeat = data.confirmation?.tasks.find(t => t.key === task.key);
  $('confirmation').hidden = !repeat;
  if (!repeat) return;
  $('confirm-task').value = task.key;
  $('confirmation').dataset.task = task.key;
  const pairs = data.confirmation.pairs;
  $('repeat-method').textContent = '기존 평가와 겹치지 않는 시드로 같은 조건의 합성 자극 '+integer(pairs)+
    '쌍을 새로 만들었습니다. 판별기를 고정하고 계수의 절댓값이 큰 뉴런 '+repeat.cells.length+'개를 그대로 사용했습니다.'+
    (task.key === 'gap' ? ' 간격 과제에서 계수의 절댓값이 공동 2위인 뉴런 중 원래 목록에서 앞선 뉴런을 골랐습니다.' : '');

  const [base,first,final] = repeat.accuracy;
  describe('repeat-scores',[
    ['원본 정확도',pct(base)],
    [data.stages[1]+' 후',pct(first)],
    ['최종 학습 후',pct(final)],
    ['최종 학습 − 원본',pp(final-base)],
    ['95% 신뢰구간',repeat.ci.map(pp).join(' ~ ')]
  ]);
  $('transfer').hidden = !repeat.orderTransfer;
  if (repeat.orderTransfer) {
    const names = [data.stages[0],data.stages[1],'최종 학습'];
    $('transfer').textContent = '방해가 없는 순서 과제의 판별기를 그대로 적용한 정확도는 '+
      repeat.orderTransfer.map((v,i) => names[i]+' '+pct(v)).join(', ')+'입니다.';
  }
  $('rate-pos').textContent = '+ '+task.positive;
  $('rate-neg').textContent = '− '+task.negative;
  const list = $('repeat-cells');
  list.replaceChildren();
  for (const n of repeat.cells) {
    const tr = el('tr');
    const name = task.cells.find(c=>c.id === n.id)?.name;
    const th = el('th',neuronName(name) || '뉴런');
    th.scope = 'row';
    th.append(el('code',n.id));
    tr.append(th);
    n.rate.forEach((rate,i) => {
      const td = el('td',pct(rate));
      td.append(el('span',' · '+n.mean[i].toFixed(2)+'회'));
      tr.append(td);
    });
    const delta = el('td',pp(n.blocked-final));
    delta.append(el('small',n.blockCI.map(pp).join(' ~ ')));
    tr.append(el('td',pct(n.without)),el('td',pct(n.blocked)),delta,
      el('td',pairChange(repeat.pairWins,n.pairWins,pairs)));
    list.append(tr);
  }
}

function initLookup() {
  neuronIds = new Set(data.neurons.ids);
  $('lookup').hidden = false;
  $('lookup-description').textContent = '전체 '+integer(neuronIds.size)+'개 뉴런에서 FlyWire ID로 찾습니다. '+
    '기존 평가 자극 '+integer(data.testPairs)+'쌍에 대한 여섯 단계와 재배선 대조군의 반응입니다.';
  $('lookup-form').onsubmit = e => {
    e.preventDefault();
    manualId = $('lookup-id').value.trim();
    showNeuron(manualId);
  };
  $('lookup-id').oninput = e => {
    manualId = e.target.value.trim();
    showNeuron(manualId,true);
  };
  $('use-selected').onclick = () => {
    manualId = null;
    showNeuron(selectedId);
  };
  $('use-input').hidden = !data.neurons.inputs.length;
  $('use-input').onclick = () => {
    manualId = data.neurons.inputs[0];
    showNeuron(manualId);
  };
}

function showNeuron(id, typing = false) {
  if (!typing) $('lookup-id').value = id;
  const known = neuronIds.has(id);
  const status = $('lookup-status');
  $('lookup-result').hidden = !known;
  if (!known) {
    const incomplete = typing && id.length < data.neurons.ids[0].length;
    status.textContent = !id || incomplete ? 'FlyWire ID를 모두 입력하세요.' : '전체 뉴런 목록에 없는 FlyWire ID입니다.';
    $('lookup-id').setAttribute('aria-invalid',String(!!id && !incomplete));
    return;
  }
  $('lookup-id').setAttribute('aria-invalid','false');
  const direct = data.neurons.inputs.includes(id);
  const records = data.neurons.active[id]?.[data.tasks.indexOf(task)];
  const name = neuronName(task.cells.find(n => n.id === id)?.name);
  const silent = !records?.some(r => r[1] > 0 || r[4] > 0);
  status.textContent = [task.title, name, direct ? '직접 자극한 입력 뉴런' : '직접 자극하지 않은 뉴런',
    silent ? '이 과제의 모든 조건에서 미발화' : null].filter(Boolean).join(' · ');
  const container = $('lookup-tables');
  container.dataset.task = task.key;
  container.replaceChildren();
  const stages = [...data.stages,'재배선 0'];
  [task.positive,task.negative].forEach((label,condition) => {
    const table = el('table');
    table.append(el('caption',(condition ? '− ' : '+ ')+label));
    const header = table.createTHead().insertRow();
    for (const title of ['단계','평균 발화 수','발화 확률','첫 발화']) {
      const th = el('th',title);
      th.scope = 'col';
      header.append(th);
    }
    const body = table.createTBody();
    stages.forEach((stageName,i) => {
      const row = body.insertRow();
      const th = el('th',stageName);
      th.scope = 'row';
      // Only known IDs absent from the sparse response map are silent by definition.
      const [mean,probability,first] = records ? records[i].slice(condition*3) : [0,0,null];
      const cell = el('td',pct(probability));
      const bar = svg('svg',{'aria-hidden':true});
      bar.append(svg('rect',{x:0,y:0,height:'100%',width:100*probability+'%'}));
      cell.prepend(bar);
      row.append(th,el('td',mean.toFixed(2)+'회'),cell,el('td',maybe(first,t=>t.toFixed(1)+' ms')));
    });
    container.append(table);
  });
}

function showWeights() {
  const query = $('filter').value.trim();
  const rows = data.weights.filter(w => w.id.includes(query) || w.to.includes(query));
  $('weight-summary').textContent = data.stages[stage]+' 단계에서 전체 연결 '+integer(data.totalEdges)+'개 중 '+
    integer(data.changed[stage])+'개의 가중치가 원본과 다릅니다.';
  $('matches').textContent = integer(rows.length)+' / '+integer(data.weights.length)+'개 연결';
  document.querySelectorAll('#edge-head button').forEach((b,i) => {
    press(b,i === stage);
    b.parentElement.classList.toggle('chosen',i === stage);
  });
  const body = document.createDocumentFragment();
  for (const w of rows) {
    const row = el('tr');
    const th = el('th');
    th.scope = 'row';
    th.append(el('code',w.id+' → '+w.to));
    row.append(th);
    w.values.forEach((v,i) => {
      const td = el('td',weight(v));
      td.classList.toggle('changed',v !== w.values[0]);
      td.classList.toggle('chosen',i === stage);
      row.append(td);
    });
    body.append(row);
  }
  if (!rows.length) {
    const empty = el('td',query ? '해당 ID의 연결이 없습니다.' : '가중치가 변경된 연결이 없습니다.');
    empty.colSpan = data.stages.length+1;
    const row = el('tr');
    row.append(empty);
    body.append(row);
  }
  $('edges').replaceChildren(body);
}
async function load() {
  $('retry').hidden = true;
  $('status').textContent = '실험 결과를 불러오는 중…';
  try {
    const res = await fetch('/api/experiment2',{cache:'no-store'});
    if (!res.ok) throw new Error('HTTP '+res.status);
    data = await res.json();
    if (data.experiment !== 'EXP-02' || data.stages.length !== 6 || data.tasks.length !== 3) {
      throw new Error('Invalid experiment data');
    }
    $('report').hidden = false;
    init();
    $('notice').hidden = true;
  } catch (error) {
    console.error(error);
    $('report').hidden = true;
    $('status').textContent = '실험 결과를 불러올 수 없습니다. 로컬 서버와 EXP-02 결과 파일을 확인하세요.';
    $('retry').hidden = false;
  }
}
$('retry').onclick = load;
load();
