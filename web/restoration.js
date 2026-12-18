'use strict';

const $ = id => document.getElementById(id);
const samples = ['기존 평가','탐색'];
const kinds = {edge:'개별 연결',source:'출발 묶음',target:'도착 묶음'};
const byKind = Object.keys(kinds);
const fmt = n => n.toLocaleString('ko-KR');
const ratio = (x,n) => fmt(x)+'/'+fmt(n);
const sign = n => n < 0 ? '−' : n > 0 ? '+' : '';
const weight = n => sign(n)+fmt(Math.abs(n));
const weights = row => weight(row.final)+' → '+weight(row.original);
const probability = p => p == null ? '—' : p === 0 ? '0' : p < .0001 ? p.toExponential(2) : p.toFixed(4);
function number(n, signed = false, digits = 4) {
  if (!n) return '0';
  const a = Math.abs(n);
  const value = a < 10 ** -digits ? a.toExponential(1) : a.toFixed(digits);
  return (signed ? sign(n) : n < 0 ? '−' : '') + value;
}
const effect = n => number(n,true);
const interval = ci => ci.map(effect).join(' ~ ');

function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function svg(tag, attrs) {
  const e = document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
  return e;
}
function stats(id,entries) {
  $(id).replaceChildren(...entries.map(([label,value]) => {
    const item = el('div');
    const dd = el('dd');
    dd.append(value);
    item.append(el('dt',label),dd);
    return item;
  }));
}

let data, rowsByKey, pinnedKey, sourceGroup;
let task = 0, split = 1, kind = 'edge';
const metric = row => row.metrics[task][split];

function makeSwitch(id, labels, onChange) {
  $(id).replaceChildren(...labels.map((name,i) => {
    const b = el('button',name);
    b.onclick = () => onChange(i);
    return b;
  }));
}
function highlight(id, index) {
  Array.from($(id).children).forEach((b,i) => b.setAttribute('aria-pressed',String(i === index)));
}

function init() {
  rowsByKey = new Map(data.rows.map(r=>[r.key,r]));
  task = data.tasks.findIndex(t=>t.key === 'order');
  stats('sample',byKind.map(k=>[kinds[k],fmt(data.rows.filter(r=>r.kind === k).length)+'개']));
  makeSwitch('tasks-switch',data.tasks.map(t=>t.name),i=>{
    task = i;
    render(pinnedKey);
  });
  makeSwitch('sample-switch',samples.map((s,i)=>s+' '+data.pairs[i]+'쌍'),i=>{
    split = i;
    render(pinnedKey);
  });
  makeSwitch('kind-switch',Object.values(kinds),i=>{
    if (kind === byKind[i]) return;
    kind = byKind[i];
    sourceGroup = null;
    render();
  });
  $('sort').onchange = () => render();
  $('query').oninput = () => { sourceGroup = null; render(); };
  $('reset').onclick = () => {
    $('query').value = '';
    render();
    $('query').focus();
  };
  $('back-group').onclick = () => {
    if (!sourceGroup) return;
    kind = sourceGroup.row.kind;
    $('query').value = sourceGroup.query;
    const key = sourceGroup.row.key;
    sourceGroup = null;
    render(key);
  };
  $('test-note').textContent = '95% 신뢰구간은 시드를 짝지어 부트스트랩으로 계산한 탐색적 구간입니다. 여러 비교를 보정하지 않았습니다. 새 표본에서는 쌍별 여유 차이의 방향을 양측 정확 부호검정으로 확인하고 전체 '+
    fmt(data.rows.length*data.tasks.length)+'개 검정에 Holm 보정을 적용했습니다. 이 p값은 정확도 변화나 효과 크기를 검정하지 않습니다.';
  const screening = data.rows.flatMap(row=>row.metrics.map(pair=>pair[1].q));
  if (screening.length && screening.every(p=>p != null && p >= .05)) {
    $('screening-note').textContent = '첫 탐색의 새 표본에서 '+fmt(screening.length)+'개 부호검정 중 Holm 보정 p값이 0.05 미만인 결과는 없었습니다.';
    $('screening-note').hidden = false;
  }
  if (data.focus?.rows?.length) showFocus(data.focus);
  render();
}

// The follow-up uses after minus before, opposite to the loss metric in the API.
function showFocus({pairs,seeds,rows,conditions}) {
  const meta = r => rowsByKey.get(r.key);
  const taskName = key => data.tasks.find(t=>t.key === key).name;
  const singles = rows.filter(r=>meta(r)?.kind === 'edge');
  const group = rows.find(r=>meta(r)?.kind === 'target');
  const type = r => meta(r)?.kind === 'edge' ? 0 : meta(r)?.kind === 'target' ? 2 : 1;
  const ordered = [...rows].sort((a,b)=>
    a.task.localeCompare(b.task) || type(a)-type(b) || a.key.localeCompare(b.key,'en',{numeric:true}));
  const target = meta(singles[0]).target;
  const trials = pairs*2;
  if (conditions?.length) {
    const panel = $('gap-columns');
    panel.replaceChildren();
    for (const [i,title] of ['짧은 간격 · 44 ms','긴 간격 · 84 ms'].entries()) {
      const column = el('div');
      column.append(el('h4',title));
      const list = conditions.filter(x=>x.task==='gap' && x.condition===i);
      for (const item of list) {
        const line=el('div',null,'gap-line');
        const bar=svg('svg',{'aria-hidden':true});
        bar.append(svg('rect',{x:0,y:0,width:100*item.correct/pairs+'%',height:'100%'}));
        const label = item.key === 'final' ? '복원 전' : item.key === 'both' ? '두 연결' : item.key;
        line.append(el('span',label),bar,el('b',item.correct+' / '+pairs),el('span',item.spikes.toFixed(2)+'회'));
        column.append(line);
      }
      panel.append(column);
    }
    $('gap-panel').hidden=false;
  }
  $('focus-link').textContent = fmt(pairs)+'쌍 후속 실험 ↓';
  $('focus-seeds').textContent = '과제별 '+fmt(pairs)+'쌍 · 시드 '+seeds.join('–');
  $('focus-summary').textContent = '첫 탐색 결과를 보고 중추 뉴런 '+target+'에 도착하는 후보 연결 '+singles.length+
    '개를 골랐습니다. 같은 분포의 새 합성 자극을 사용했고, 회로를 다시 학습하거나 판별 기준을 바꾸지 않았습니다.';
  $('focus-correct').textContent = '정답 수 / '+fmt(trials);
  $('focus-wins').textContent = '순위 일치 / '+fmt(pairs)+'쌍';
  const table = $('focus-rows');
  const raw = $('focus-raw');
  table.replaceChildren();
  raw.replaceChildren();
  const pp = v => number(v*100,true,2);
  function change(v,ci,format) {
    const cell = el('td',format(v));
    cell.append(el('small',format(-ci[1])+' ~ '+format(-ci[0])));
    return cell;
  }
  function pValue(p) {
    if (p == null) return el('td','—');
    const value = p > 0 && p < .001 ? p.toExponential(5) : p.toPrecision(6);
    const td = el('td',value,p < .05 ? 'below' : '');
    td.title = String(p);
    return td;
  }
  for (const r of ordered) {
    const row = el('tr');
    const th = el('th',taskName(r.task)+' · '+(r.key==='both'?'두 연결':r.key));
    th.scope = 'row';
    if (r.q == null) th.append(el('small','기술 통계'));
    row.append(th,el('td',fmt(r.base.correct)+' → '+fmt(r.correct)),
      change((r.correct-r.base.correct)/trials,r.correctCI,pp),
      el('td',fmt(r.base.wins)+' → '+fmt(r.wins)),change(-r.delta,r.ci,effect),
      pValue(r.correctQ),pValue(r.q));
    const labels = ['', $('focus-correct').textContent,'정확도 변화 (%p)',$('focus-wins').textContent,
      '판별 여유 변화','정답 수 보정 p','판별 여유 보정 p'];
    Array.from(row.children).forEach((cell,i)=>cell.dataset.label = labels[i]);
    table.append(row);
    if (type(r) === 0) {
      raw.append(el('p',r.key+' · '+meta(r).source+' → '+target+' · 가중치 '+weights(meta(r))+
        ' · 정답 수 p = '+r.correctQ+' · 판별 여유 p = '+r.q));
    }
  }
  const joined = rows.find(r=>type(r) === 1);
  const components = ordered.filter(r=>r.task === joined.task && type(r) === 0).map(r=>r.key);
  $('focus-groups').textContent = '두 연결은 '+components.join(' + ')+' 동시 복원, '+group.key+'은 이 뉴런에 들어오는 변경 연결 '+
    meta(group).n+'개 전체의 복원입니다. 두 방식은 기술 통계만 제시합니다. 순위 일치는 같은 시드에서 + 조건 점수가 − 조건보다 높은 쌍의 수입니다.';
  const tests = singles.reduce((n,r)=>n+Number(r.q!=null)+Number(r.correctQ!=null),0);
  $('focus-test').textContent = '개별 연결마다 시드 쌍별 정답 수와 판별 여유의 증감 방향을 양측 정확 부호검정으로 비교했습니다. 동점은 제외하고 '+
    tests+'건을 함께 Holm 보정했습니다. 기준은 보정 p값 0.05 미만이며 평균 변화량의 크기를 검정하지 않습니다.';
  $('focus').hidden = $('focus-link').hidden = false;
}

function matches(row,query) {
  if (!query) return true;
  return row.members.some(key => {
    const edge = rowsByKey.get(key);
    return edge.source.includes(query) || edge.target.includes(query);
  });
}

// The axis remains identical while filtering by neuron, including interval endpoints.
function axisLimit(rows) {
  let maximum = 0;
  for (const row of rows) {
    const m = metric(row);
    maximum = Math.max(maximum,Math.abs(m.delta),...m.ci.map(Math.abs));
  }
  if (!maximum) return 1;
  const unit = 10 ** Math.floor(Math.log10(maximum)-1);
  return Math.ceil(maximum/unit)*unit;
}
function graph(m,limit) {
  const x = n => 50+48*n/limit+'%';
  const chart = svg('svg',{'aria-hidden':true});
  chart.append(svg('line',{x1:'50%',x2:'50%',y1:0,y2:'100%',class:'origin'}));
  chart.append(svg('rect',{x:x(Math.min(0,m.delta)),y:17,width:48*Math.abs(m.delta)/limit+'%',height:7,
    class:m.delta > 0 ? 'bar loss' : 'bar'}));
  chart.append(svg('line',{x1:x(m.ci[0]),x2:x(m.ci[1]),y1:32,y2:32,class:'interval'}));
  for (const v of m.ci) chart.append(svg('line',{x1:x(v),x2:x(v),y1:29,y2:35,class:'interval'}));
  chart.append(svg('circle',{cx:x(m.delta),cy:32,r:2.2,class:'point'}));
  return chart;
}

function rowButton(row,limit) {
  const b = el('button',null,'result');
  b.dataset.key = row.key;
  const label = el('span');
  if (row.kind === 'edge') {
    label.append(el('code',row.source),el('code','↳ '+row.target));
  } else {
    label.append(el('code',row[row.kind]),el('small','연결 '+row.n+'개'));
  }
  const m = metric(row);
  b.title = (row.kind === 'edge' ? row.source+' → '+row.target : row[row.kind])+
    ' · 여유 차이 '+effect(m.delta)+' · 95% 신뢰구간 '+interval(m.ci);
  b.setAttribute('aria-label',b.title);
  b.append(label,graph(m,limit),el('span',effect(m.delta)));
  b.onclick = () => {
    pinnedKey = row.key;
    selectRow(row);
  };
  return b;
}
function render(preferred) {
  highlight('tasks-switch',task);
  highlight('sample-switch',split);
  highlight('kind-switch',byKind.indexOf(kind));
  const current = data.tasks[task];
  const base = current.base[split];
  const pairs = data.pairs[split];
  $('baseline-name').textContent = current.name+' · '+samples[split]+' '+pairs+'쌍';
  stats('baseline',[
    ['평균 판별 여유',number(base.margin)],['정답 시행',ratio(base.correct,2*pairs)],['+ 점수가 높은 쌍',ratio(base.wins,pairs)]
  ]);

  const all = data.rows.filter(r=>r.kind === kind);
  const query = $('query').value.trim();
  const visible = all.filter(r=>matches(r,query));
  const mode = $('sort').value;
  const rank = v => mode === 'loss' ? v : mode === 'gain' ? -v : Math.abs(v);
  visible.sort((a,b)=>rank(metric(b).delta)-rank(metric(a).delta));
  const limit = axisLimit(all);
  $('scale').replaceChildren(...[-limit,0,limit].map(n=>el('span',number(n,true))));
  $('count').textContent = fmt(visible.length)+' / '+fmt(all.length)+'개';
  $('row-note').textContent = kind === 'edge'
    ? '위는 출발 뉴런, 아래는 도착 뉴런의 FlyWire ID입니다. 행을 누르면 두 표본의 결과를 비교할 수 있습니다.'
    : (kind === 'source' ? '같은 뉴런에서 나간' : '같은 뉴런으로 들어온')+
      ' 변경 연결이 두 개 이상인 묶음입니다. 검색은 각 연결의 양쪽 ID를 모두 확인합니다.';
  $('empty').hidden = !!visible.length;
  $('jump').hidden = !visible.length;
  $('rows').replaceChildren(...visible.map(row=>rowButton(row,limit)));
  const next = visible.find(row=>row.key === preferred) ?? visible[0];
  pinnedKey = preferred === next?.key ? preferred : null;
  $('rows').scrollTop = 0;
  selectRow(next);
  if (preferred && next) {
    const button = $('rows').querySelector('[aria-pressed=true]');
    $('rows').scrollTop = button.getBoundingClientRect().top - $('rows').getBoundingClientRect().top - 60;
  }
}

function selectRow(row) {
  for (const b of $('rows').children) b.setAttribute('aria-pressed',String(b.dataset.key === row?.key));
  $('detail-body').hidden = !row;
  $('no-detail').hidden = !!row;
  if (!row) return;
  $('chosen').textContent = kinds[row.kind]+(row.kind === 'edge' ? '' : ' · 연결 '+row.n+'개');
  $('back-group').hidden = !sourceGroup;
  const ids = [];
  if (row.source) ids.push(['출발 뉴런',el('code',row.source)]);
  if (row.target) ids.push(['도착 뉴런',el('code',row.target)]);
  if (row.kind === 'edge') ids.push(['가중치 · 최종 → 원본',weights(row)]);
  stats('identifiers',ids);
  const m = metric(row);
  $('effect-name').textContent = data.tasks[task].name+' · '+samples[split]+' · 판별 여유 차이';
  $('effect').textContent = effect(m.delta);
  $('direction').textContent = m.delta > 0 ? '복원 후 감소' : m.delta < 0 ? '복원 후 증가' : '변화 없음';
  $('interval').textContent = '보정 전 95% 신뢰구간 '+interval(m.ci);
  compare(row);
  showGroup(row);
}

function compare(row) {
  const metrics = row.metrics[task];
  const base = data.tasks[task].base;
  const sampleClass = i => split === i ? 'current-sample' : '';
  $('contrast-head').replaceChildren(el('th','평가 지표'),...samples.map((s,i)=>el('th',s+' '+data.pairs[i]+'쌍',sampleClass(i))));
  const body = $('contrast-rows');
  body.replaceChildren();
  function add(label,format,cls) {
    const tr = el('tr',null,cls);
    const th = el('th',label);
    th.scope = 'row';
    tr.append(th,...metrics.map((m,i)=>el('td',format(m,base[i],data.pairs[i],i),sampleClass(i))));
    body.append(tr);
  }
  const original = data.tasks[task].original;
  if (original) add('학습 전 여유',(_,b,n,i)=>number(original[i].margin));
  add('복원 전 여유',(_,b)=>number(b.margin));
  add('복원 후 여유',m=>number(m.margin));
  add('여유 차이',m=>effect(m.delta));
  add('95% 구간',m=>interval(m.ci),'interval-row');
  add('정답 시행',(m,b,n)=>ratio(b.correct,2*n)+' → '+ratio(m.correct,2*n));
  add('순위 일치',(m,b,n)=>ratio(b.wins,n)+' → '+ratio(m.wins,n));
  add('발화 기록 변화',(m,b,n)=>ratio(m.changed,2*n));
  add('예측 변경',(m,b,n)=>ratio(m.flips,2*n));
  if (metrics.every(m=>m.hurtPairs != null && m.helpPairs != null)) {
    add('여유 감소 / 증가',m=>m.hurtPairs+'쌍 / '+m.helpPairs+'쌍');
  }
  add('Holm 보정 p',m=>probability(m.q));
}

function showGroup(row) {
  const grouped = row.kind !== 'edge';
  $('membership').hidden = !grouped;
  const control = grouped && data.controls.find(c=>c.n === row.n);
  $('matched').hidden = !control;
  if (!grouped) return;
  if (control) {
    $('control-note').textContent = '변경된 연결 중 '+row.n+'개를 무작위로 뽑아 복원한 '+control.draws+
      '개 묶음의 여유 차이입니다. 크기만 맞춘 참고 범위로, 유의성 검정에는 쓰지 않았습니다.';
    $('control-range').replaceChildren(...control.range[task].map((values,i)=>{
      const tr = el('tr',null,i === split ? 'current-sample' : '');
      tr.append(el('th',samples[i]),...values.map(v=>el('td',effect(v))));
      return tr;
    }));
  }
  $('members-title').textContent = '묶음의 '+(row.kind === 'source' ? '도착' : '출발')+' 뉴런 · 가중치 최종 → 원본';
  $('members').replaceChildren(...row.members.map(key=>{
    const edge = rowsByKey.get(key);
    const b = el('button',null,'member');
    b.append(el('code',row.kind === 'source' ? edge.target : edge.source),el('span',weights(edge)+' ↗'));
    b.onclick = () => {
      sourceGroup = {row,query:$('query').value};
      $('query').value = '';
      kind = 'edge';
      render(edge.key);
      $('detail').scrollIntoView({block:'nearest'});
      $('back-group').focus({preventScroll:true});
    };
    return b;
  }));
  $('members').scrollTop = 0;
}

async function load() {
  $('retry').hidden = true;
  $('status').textContent = '복원 결과를 불러오는 중…';
  try {
    const response = await fetch('/api/restoration',{cache:'no-store'});
    if (!response.ok) throw new Error('HTTP '+response.status);
    data = await response.json();
    if (!data.rows?.length || !data.tasks?.some(t=>t.key === 'order') || data.pairs?.length !== 2) {
      throw new Error('Invalid restoration data');
    }
    init();
    $('notice').hidden = true;
    $('report').hidden = false;
    if (location.hash === '#focus' && !$('focus').hidden) $('focus').scrollIntoView();
  } catch (error) {
    console.error(error);
    $('report').hidden = true;
    $('status').textContent = '연결 복원 결과를 불러올 수 없습니다. 로컬 서버와 EXP-02R 결과 파일을 확인하세요.';
    $('retry').hidden = false;
  }
}
$('retry').onclick = load;
load();
