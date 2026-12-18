'use strict';

const $ = id => document.getElementById(id);
const tasks = ['순서', '간격', '방해 속 순서'];
const metrics = ['세 과제 최저', ...tasks];
const percent = (n, total) => (100 * n / total).toFixed(1) + '%';
const signed = n => (n < 0 ? '−' : n > 0 ? '+' : '') + Math.abs(n).toFixed(2);
const weights = row => 'e8 ' + row.e8 + '　e12 ' + row.e12;
const bar = (n, max) => {
  const track = el('span', '', 'track');
  const fill = el('i');
  fill.style.width = (max ? 100 * n / max : 0) + '%';
  track.append(fill);
  return track;
};

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function buttons(id, titles, onChange) {
  const items = titles.map((title, i) => {
    const button = el('button', title);
    button.onclick = () => {
      items.forEach(item => item.setAttribute('aria-pressed', item === button));
      onChange(i);
    };
    return button;
  });
  $(id).replaceChildren(...items);
  items[0].click();
}

function addRow(target, cells) {
  const tr = $(target).insertRow();
  cells.forEach((value, i) => {
    const cell = el(i ? 'td' : 'th');
    if (!i) cell.scope = 'row';
    if (Array.isArray(value)) cell.append(value[0], el('small', value[1]));
    else cell.append(value);
    tr.append(cell);
  });
  return tr;
}

function inference({lo, hi, q}) {
  return [signed(lo) + ' ~ ' + signed(hi),
    q == null ? '—' : q < .001 ? '< 0.001' : q.toFixed(3)];
}

function initGrid({grid, selected}) {
  const candidate = grid.find(row => row.name === selected);
  const final = grid.find(row => row.name === 'g44');
  let chosen = candidate;
  let metric;
  const value = row => metric ? row.fixed[metric - 1] : Math.min(...row.fixed);
  const marker = row => (row === candidate ? '★' : '') + (row === final ? '◆' : '');
  const map = $('grid');
  map.replaceChildren(el('span', 'e8 / e12'));
  for (const row of grid.slice(0, 5)) map.append(el('span', row.e12));
  const cells = grid.map((row, i) => {
    if (i % 5 === 0) map.append(el('span', row.e8));
    const b = el('button');
    b.onclick = () => inspect(row);
    map.append(b);
    return b;
  });

  function inspect(row) {
    chosen = row;
    cells.forEach((cell, i) => cell.setAttribute('aria-pressed', grid[i] === chosen));
    $('weights-title').textContent = weights(row);
    $('which').textContent = [row === candidate && '★ 후보', row === final && '◆ 최종'].filter(Boolean).join(' · ');
    $('score-label').textContent = metrics[metric] + ' 정답률';
    $('score').textContent = percent(value(row), 256);
    $('difference').textContent = '최종 대비 ' + signed(100 * (value(row) - value(final)) / 256) + '%p';
    $('scores').replaceChildren(...row.fixed.map((n, i) => {
      const line = el('div', '', 'score-line');
      line.dataset.task = ['order', 'gap', 'noise'][i];
      line.append(el('span', tasks[i]), bar(n, 256), el('small', n + '/256'), el('b', percent(n, 256)));
      return line;
    }));
  }

  $('candidate').onclick = () => inspect(candidate);
  $('final').onclick = () => inspect(final);
  buttons('metric', metrics, index => {
    metric = index;
    const values = grid.map(value);
    const min = Math.min(...values), max = Math.max(...values);
    $('low').textContent = percent(min, 256);
    $('high').textContent = percent(max, 256);
    cells.forEach((cell, i) => {
      const row = grid[i];
      const label = weights(row) + ' · ' + metrics[index] + ' ' + percent(values[i], 256)
        + (row === candidate ? ' · 후보' : '') + (row === final ? ' · 최종' : '');
      cell.setAttribute('aria-label', label);
      cell.title = label;
      const level = (values[i] - min) / (max - min || 1);
      cell.style.setProperty('--level', (100 * level) + '%');
      cell.classList.toggle('bright', level > .5);
      cell.replaceChildren((100 * values[i] / 256).toFixed(1), el('small', marker(row)));
    });
    inspect(chosen);
  });
}

function initValidation(data) {
  const names = {original:'원본', final:'최종', selected:'후보'};
  const methods = {
    fixed:'12개 뉴런의 계수와 0점 기준을 고정했습니다.',
    cal:'별도 시드 6200~6263에서 두 종류의 평균 점수 중간값으로 기준만 조정했습니다.',
    refit:'별도 시드 6200~6263에서 같은 12개 뉴런의 릿지 계수를 다시 맞췄습니다.'
  };
  function render() {
    const sample = $('sample-choice').value;
    const rows = data[sample];
    const reader = $('reader').value;
    const total = sample === 'test' ? 512 : 256;
    const main = sample === 'test' && reader === 'fixed';
    $('validation-note').textContent = (main ? '주 분석 · ' : '탐색 · ') + (sample === 'test'
      ? '시드 6600~6855에서 기존 입력 분할을 유지했습니다. '
      : '시드 7000~7127에서 10개 입력 쌍 중 앞 5개 쌍의 A/B 소속을 맞바꿨습니다. ') + methods[reader];
    $('validation-rows').replaceChildren();
    for (const row of rows) {
      const label = row.name === 'original' ? names.original : [names[row.name], row.e8 + ', ' + row.e12];
      const counts = row[reader];
      const tr = addRow('validation-rows', [label, ...[...counts, Math.min(...counts)].map(n =>
        [percent(n, total), n + '/' + total])]);
      if (row.name === 'selected') tr.className = 'selected';
    }
    document.querySelectorAll('.inference').forEach(cell => cell.hidden = !main);
    $('contrasts').replaceChildren();
    const counts = name => rows.find(row => row.name === name)[reader];
    tasks.forEach((task, i) => {
      const diff = 100 * (counts('selected')[i] - counts('final')[i]) / total;
      addRow('contrasts', [task, signed(diff), ...(main ? inference(data.contrasts[i]) : [])]);
    });
    const worst = 100 * (Math.min(...counts('selected')) - Math.min(...counts('final'))) / total;
    const interval = data.worst ? inference(data.worst) : ['—', '—'];
    addRow('contrasts', ['세 과제 최저', signed(worst), ...(main ? interval : [])]);
    $('contrast-note').textContent = main
      ? '시드 쌍을 10,000회 재표집한 95% 구간입니다. 정답 수 변화 방향의 양측 정확 부호검정 3개에 Holm 보정을 적용했습니다.'
      : '탐색 결과입니다. 구간과 보정 p값은 고정 판별기의 독립 검증에서만 제시합니다.';
  }
  $('sample-choice').onchange = $('reader').onchange = render;
  render();
}

const labels = {
  zero:'무자극', S:'단맛', B:'쓴맛', W:'물', SB:'단맛 + 쓴맛', SW:'단맛 + 물', BW:'쓴맛 + 물',
  SBW:'단맛 + 쓴맛 + 물', half:'단맛 절반', mixB:'단맛 + 쓴맛', mixW:'단맛 + 물', mixBW:'단맛 + 쓴맛 + 물',
  C:'JO-CE', F:'JO-F', SC:'단맛 + JO-CE', SF:'단맛 + JO-F'
};
const cuts = {
  E12:'CB0366 출력 차단', T:'공통 중추 출력 차단', D:'DNge062 출력 차단', TD:'중추 → DNge062 차단',
  E12D:'CB0366 → DNge062 차단', both:'두 연결 동시 차단', control:'다른 연결 차단', restore:'두 연결 복원'
};

function intervention(key, name) {
  return {
    title:name + ' 개입', base:key, initial:key + '-both',
    keys:[key, ...Object.keys(cuts).map(c => key + '-' + c)],
    note:'탐색 · ' + name + ' 자극을 고정하고 출력이나 개별 연결을 차단했습니다. 개입 전과 복원 후의 발화도 비교할 수 있습니다.'
  };
}
const groups = [
  {title:'동시 자극', base:'S', initial:'SW', keys:['zero','S','B','W','SB','SW','BW','SBW'],
    note:'단맛·쓴맛·물 자극을 각각 줄 때와 동시에 줄 때를 비교합니다. 조건을 누르면 단맛 단독과 시간별 발화를 비교할 수 있습니다.'},
  {title:'총량 통제', base:'S', initial:'mixW', keys:['S','half','mixB','mixW','mixBW'],
    note:'혼합 조건의 펄스 총량을 단맛 단독과 같은 840회로 맞췄습니다. 두 종류는 420회씩, 세 종류는 단맛 210회·쓴맛 210회·물 420회입니다. 자극 시점은 다를 수 있습니다.'},
  intervention('S', '단맛'), intervention('SW', '단맛 + 물'),
  {title:'더듬이', base:'S', initial:'SC', keys:['S','C','F','SC','SF'],
    note:'탐색 · JO-CE 70개와 JO-F 60개에 뉴런당 60회씩 펄스를 줬습니다. 관측 뉴런을 바꿔 aBN1과 MN9을 확인하세요. 실제 행동이나 논문 수치의 재현 여부는 판단할 수 없습니다.'}
];

function drawTrace(series) {
  const max = Math.max(...series.flatMap(item => item.data.bins));
  const top = Math.ceil(max * 10) / 10 || 1;
  const plot = el('div', '', 'bins');
  const ticks = el('div', '', 'ticks');
  $('trace-key').replaceChildren(...series.map(({label}) => el('span', label)));
  for (let i = 0; i < 20; i++) {
    const bin = el('button');
    const values = series.map(({data}) => data.bins[i]);
    const time = (i * 25) + '–' + ((i + 1) * 25) + ' ms';
    const caption = time + ' · ' + values.map((value, j) => series[j].label + ' ' + value.toFixed(3)).join(' / ');
    bin.setAttribute('aria-label', caption);
    bin.onfocus = bin.onpointerenter = bin.onclick = () => {
      for (const other of plot.children) other.classList.toggle('active', other === bin);
      $('bin-value').textContent = caption;
    };
    for (const value of values) {
      const column = el('i');
      column.style.height = (100 * value / top) + '%';
      bin.append(column);
    }
    plot.append(bin);
  }
  for (const value of [0,100,200,300,400,500]) {
    const mark = el('span', value);
    mark.style.left = value / 5 + '%';
    ticks.append(mark);
  }
  const axis = el('div', '', 'vertical');
  axis.append(el('span', top.toFixed(1)), el('span', '0'));
  $('trace').replaceChildren(axis, plot, ticks);
  $('bin-value').textContent = '막대를 누르면 25 ms 구간의 평균 발화 수를 볼 수 있습니다.';
}

function initSense({rows, comparisons}) {
  const byName = new Map(rows.map(row => [row.name, row]));
  const selector = $('node');
  let group, selected;
  function label(key) {
    return cuts[key.split('-')[1]] || labels[key];
  }
  function render() {
    const node = selector.value;
    const get = key => byName.get(key).nodes[node];
    const max = Math.max(...group.keys.map(key => get(key).mean));
    const buttons = group.keys.map(key => {
      const b = el('button', '', 'condition');
      b.append(el('span', label(key)), el('small', byName.get(key).pulses.toLocaleString('ko-KR')),
        bar(get(key).mean, max), el('b', get(key).mean.toFixed(2)));
      b.onclick = () => inspect(key);
      return b;
    });
    function inspect(key) {
      selected = key;
      buttons.forEach((item, i) => item.setAttribute('aria-pressed', group.keys[i] === key));
      const series = [...new Set([key, group.base])].map(k => ({label:label(k), data:get(k)}));
      $('trace-title').textContent = selector.selectedOptions[0].text + ' · 25 ms당 평균 발화 수';
      drawTrace(series);
      $('node-summary').replaceChildren();
      for (const {label, data} of series) {
        addRow('node-summary', [label, data.mean.toFixed(2), data.active + '/64',
          data.latency == null ? '—' : data.latency.toFixed(2) + ' ms']);
      }
      const {pulses, inputMean, otherMean} = byName.get(key);
      const totals = [['선택 조건', label(key)], ['외부 펄스', pulses.toLocaleString('ko-KR')],
        ['입력 뉴런 평균 발화', inputMean?.toFixed(2)], ['나머지 평균 발화 · MN9 포함', otherMean?.toFixed(2)]];
      $('totals').replaceChildren(...totals.map(([title, value]) => {
        const item = el('div');
        item.append(el('dt', title), el('dd', value ?? '—'));
        return item;
      }));
    }
    $('row-title').textContent = group.title.includes('개입') ? '자극 및 개입' : '자극 조건';
    $('conditions').replaceChildren(...buttons);
    inspect(selected);
  }
  selector.onchange = render;
  buttons('group', groups.map(group => group.title), i => {
    group = groups[i];
    selected = group.initial;
    selector.value = group.title === '더듬이' ? 'aBN1' : 'MN9';
    $('group-note').textContent = group.note;
    render();
  });
  $('sense-rows').replaceChildren();
  for (const test of comparisons) {
    const title = labels[test.name];
    const ref = test.ref === 'S' ? '단맛' : '단맛과 ' + labels[test.ref.slice(-1)] + '의 합';
    addRow('sense-rows', [test.name.startsWith('mix') ? [title, '총량 840회'] : title,
      ref, signed(test.delta), ...inference(test)]);
  }
}

async function load() {
  $('retry').hidden = true;
  $('status').textContent = '두 실험의 결과를 불러오는 중…';
  try {
    const response = await fetch('/api/balance');
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json();
    if (data.version !== 1) throw new Error('Unexpected report version');
    initGrid(data.balance);
    initValidation(data.balance);
    initSense(data.sense);
    const result = data.balance;
    const floor = row => Math.min(...row.fixed);
    const candidate = result.grid.find(row => row.name === result.selected);
    const low = name => percent(floor(result.test.find(row => row.name === name)), 512);
    $('baseline-note').textContent = '세 과제 최저 정답 수 · 선택 표본에서 격자 밖 원본 ' +
      floor(result.reference) + '/256, 후보 ' + floor(candidate) + '/256. 별도 검증에서 원본 ' +
      low('original') + ', 후보 ' + low('selected') + ', 최종 ' + low('final') + '입니다.';
    const check = data.coverage;
    const fmt = n => n.toLocaleString('ko-KR');
    $('replayed').textContent = check ? '발화 대조 · 판별 실험 ' + fmt(check.balanceTotal) +
      '회 중 검증과 재분할 전체 ' + fmt(check.holdoutChecked) + '회를 포함한 ' +
      fmt(check.balanceChecked) + '회를 CPU와 MLX로 비교했습니다. 감각 실험 ' +
      fmt(check.senseTotal) + '회 중 ' + check.senseChecked +
      '회는 같은 MLX 엔진의 두 계산 방식으로 비교했습니다. 대조한 발화 시각과 뉴런이 모두 일치했습니다.' :
      '교차 검증 기록이 없습니다.';
    $('notice').hidden = true;
    $('report').hidden = false;
    if (location.hash) $(location.hash.slice(1))?.scrollIntoView();
  } catch (error) {
    console.error(error);
    $('status').textContent = '실험 결과를 불러올 수 없습니다. 보고서와 서버 상태를 확인하세요.';
    $('retry').hidden = false;
  }
}
$('retry').onclick = load;
load();
