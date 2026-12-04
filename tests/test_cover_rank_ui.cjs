const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function page() {
  const warnings = [];
  const context = vm.createContext({
    console: {warn: (...x) => warnings.push(x.join(' ')), error: (...x) => warnings.push(x.join(' ')), info: () => {}},
    URLSearchParams, location: {search: '', hash: ''}, navigator: {},
    localStorage: {getItem: () => null}, sessionStorage: {getItem: () => null},
    history: {replaceState() {}}, fetch() { return Promise.reject(new Error('未请求')); },
  });
  context.window = context;
  vm.runInContext(fs.readFileSync('src/web/static/vendor/vue-3.5.24.js', 'utf8'), context);
  const Vue = context.Vue;
  let options;
  context.Vue = {...Vue, createApp: value => { options = value; return {mount() {}}; }};
  const html = fs.readFileSync('src/web/static/pools.html', 'utf8');
  vm.runInContext(html.match(/<script>\s*(Vue\.createApp[\s\S]*?)<\/script>/)[1], context);
  const state = options.data();
  for (const [name, fn] of Object.entries(options.methods)) state[name] = fn.bind(state);
  for (const [name, fn] of Object.entries(options.computed)) {
    Object.defineProperty(state, name, {configurable: true, get: () => fn.call(state)});
  }
  const template = html.slice(html.indexOf('<main id="app"'), html.indexOf('</main>') + 7);
  const decodeEntities = text => text.replace(/&(amp|lt|gt|quot|apos|times);/g,
    (_, key) => ({amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",times:'×'}[key]));
  const render = Vue.compile(template, {decodeEntities}).bind(state);
  return {state, warnings, render: () => render(state, [])};
}

function nodes(value, result = []) {
  if (Array.isArray(value)) for (const node of value) nodes(node, result);
  else if (value && typeof value === 'object') {
    result.push(value);
    if (Array.isArray(value.children)) nodes(value.children, result);
  }
  return result;
}

function textOf(node) {
  return nodes(node).filter(item => typeof item.children === 'string').map(item => item.children).join(' ');
}

function ranking() {
  return Array.from({length: 80}, (_, i) => i + 1);
}

test('cover-all ranking is sorted by the prefix that contains every winning number', () => {
  const html = fs.readFileSync('src/web/static/pools.html', 'utf8');
  assert.match(html, /覆盖全部20个开奖号所需的最短前缀/);
  assert.match(html, /不替换主排序，也不改本期冻结号码池/);
  const {state, warnings, render} = page();
  state.issue = '2026302';
  state.view = {status: 'settled', data_cutoff: '2026301', draw_numbers: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    frozen_fusion: {available: false}, uniform_reference: {expected_prefix: {10: 38.57, 15: 57.86, 18: 69.43, 20: 77.14}},
    algorithms: [
      {name: 'fusion_adaptive', label: '自适应融合（线上主排序）', ranking: ranking(), need: {10: 40, 15: 60, 18: 74, 20: 79}, winning_ranks: []},
      {name: 'cover_rank', label: '全覆盖最小池排序（研究候选）', ranking: ranking(), need: {10: 30, 15: 50, 18: 68, 20: 74}, winning_ranks: []},
    ]};
  state.overview = {issues: [{issue: '2026302', settled: true}], report: {periods: 2, first_issue: '2021036', last_issue: '2026302', inference: '探索性结果',
    uniform_reference: {expected_prefix: {10: 38.57, 15: 57.86, 18: 69.43, 20: 77.14}, probability_prefix_at_most: {20: {70: 0.2}}},
    algorithms: {
      fusion_adaptive: {label: '自适应融合（线上主排序）', targets: {10: {mean: 40, minus_uniform_expectation: 1, holm_p: 1}, 15: {mean: 60, minus_uniform_expectation: 1, holm_p: 1}, 18: {mean: 74, minus_uniform_expectation: 1, holm_p: 1}, 20: {mean: 78.2, minus_uniform_expectation: 1, holm_p: 1, share_at_most: {70: 0.1}, min: 40, max: 80}}},
      cover_rank: {label: '全覆盖最小池排序（研究候选）', targets: {10: {mean: 39, minus_uniform_expectation: 0, holm_p: 1}, 15: {mean: 58, minus_uniform_expectation: 0, holm_p: 1}, 18: {mean: 70, minus_uniform_expectation: 0, holm_p: 1}, 20: {mean: 76.4, minus_uniform_expectation: -0.7, holm_p: 1, share_at_most: {70: 0.2}, min: 35, max: 80}}},
    }}};
  state.algoSort = 'need20';
  state.panel = 'study';
  assert.equal(Array.from(state.sortedAlgorithms, item => item.name).join(','), 'cover_rank,fusion_adaptive');
  state.coverStudy = {available: true, sha256: 'abc', payload: {periods: 2023, gate: {historical_pass: false},
    strategies: {cover_rank: {full: {minimum_prefix_for_all: 77.01, top20_hits: 5.01}, recent400: {minimum_prefix_for_all: 76.5}},
      uniform: {full: {minimum_prefix_for_all: 77.22, top20_hits: 5}, recent400: {minimum_prefix_for_all: 77.4}}}}};
  const card = nodes(render()).find(node => node.props && node.props.id === 'cover-rank-evaluation');
  assert.ok(card);
  const text = textOf(card);
  assert.match(text, /未通过替换验证，保留为研究候选/);
  assert.match(text, /至少少用1个号码/);
  assert.match(text, /77\.01/);
  assert.match(text, /全覆盖最小池排序（候选）/);
  assert.equal(nodes(render()).some(node => node.props && node.props.id === 'cover-evaluation-table'), true);
  state.coverStudy = null;
  assert.equal(nodes(render()).some(node => node.props && node.props.id === 'cover-rank-evaluation'), false);
  state.panel = 'rank';
  state.view.algorithms[1].winning_ranks = [10, 74];
  const drawn = nodes(render());
  assert.equal(drawn.some(node => node.props && node.props.id === 'algorithm-table'), true);
  assert.equal(drawn.some(node => node.props && node.props.id === 'frozen-pools'), false);
  assert.equal(drawn.filter(node => node.props && node.props['data-dist']).length, 2);
  const hits = drawn.filter(node => node.props && node.props.class === 'dist-hit');
  assert.deepEqual(hits.map(node => node.props.style.left), ['11.875%', '91.875%']);
  const board = drawn.find(node => node.props && node.props.id === 'ranked-numbers');
  const line = nodes(board).find(node => node.props && node.props['data-ranked'] === 'fusion_adaptive');
  const nums = nodes(line).filter(node => node.props && node.props['data-hit']);
  assert.equal(nums.length, 80);
  assert.equal(nums[0].props['data-rank'], 1);
  assert.equal(nums.filter(node => node.props['data-hit'] === '1').length, 20);
  assert.equal(textOf(nums[0]).trim(), '01');
  state.rankSpan = 20;
  const shortened = nodes(nodes(render()).find(node => node.props && node.props['data-ranked'] === 'cover_rank')).filter(node => node.props && node.props['data-hit']);
  assert.equal(shortened.length, 20);
  state.panel = 'pools';
  state.pools = [
    {name: 'a', bets: 1, cost: 2, unique_numbers: [1, 2], covered_winner_count: 1},
    {name: 'b', bets: 2, cost: 4, unique_numbers: [3, 4, 5], covered_winner_count: 0},
  ];
  const pools = nodes(render()).find(node => node.props && node.props.id === 'frozen-pools');
  assert.ok(pools);
  assert.equal(nodes(pools).filter(node => node.props && node.props.id === 'opened-pool').length, 1);
  assert.equal(nodes(render()).some(node => node.props && node.props.id === 'algorithm-coverage'), false);
  assert.equal(nodes(render()).some(node => node.props && node.props.id === 'ranked-numbers'), false);
  assert.deepEqual(warnings.filter(item => !item.includes('withDirectives')), []);
});

test('frozen-pool frequency orders stay off the algorithm chart', () => {
  const html = fs.readFileSync('src/web/static/pools.html', 'utf8');
  assert.doesNotMatch(html, /id="cross-rank-note"/);
  assert.doesNotMatch(html, /冻结池推导/);
  assert.doesNotMatch(html, /7单模型频次＋融合破同频/);
  const {state, warnings, render} = page();
  state.panel = 'rank';
  state.issue = '2026304';
  state.overview = {issues: [{issue: '2026304', settled: true}], report: {algorithms: {}}};
  state.view = {status: 'settled', data_cutoff: '2026303', draw_numbers: ranking().slice(0, 20),
    frozen_fusion: {available: true, matches_recomputed: true}, uniform_reference: {expected_prefix: {10: 38.57, 15: 57.86, 18: 69.43, 20: 77.14}},
    algorithms: [{name: 'fusion_adaptive', label: '自适应融合（线上主排序）', ranking: ranking(), need: {10: 40, 15: 60, 18: 74, 20: 79}, winning_ranks: [10, 74]}]};
  const drawn = nodes(render());
  assert.equal(drawn.filter(node => node.props && node.props['data-ranked']).length, 1);
  assert.equal(drawn.some(node => node.props && node.props.id === 'cross-rank-note'), false);
  assert.deepEqual(warnings.filter(item => !item.includes('withDirectives')), []);
});

test('full-history refit is shown for observation and stays out of the causal sort', () => {
  const {state, warnings, render} = page();
  state.panel = 'rank';
  state.issue = '2026304';
  state.overview = {issues: [{issue: '2026304', settled: true}], report: {algorithms: {}}};
  state.view = {status: 'settled', data_cutoff: '2026303', draw_numbers: ranking().slice(0, 20),
    frozen_fusion: {available: true, matches_recomputed: true},
    uniform_reference: {expected_prefix: {10: 38.57, 15: 57.86, 18: 69.43, 20: 77.14}},
    algorithms: [
      {name: 'fusion_adaptive', label: '自适应融合（线上主排序）', ranking: ranking(), need: {10: 40, 15: 60, 18: 74, 20: 79}, winning_ranks: [10, 74]},
      {name: 'cover_rank', label: '全覆盖最小池排序（研究候选）', ranking: ranking(), need: {10: 30, 15: 50, 18: 68, 20: 50}, winning_ranks: [10, 50]},
    ],
    observational: {available: true, name: 'full_history_cover', label: '全历史拟合·全覆盖（仅观察）', observational: true,
      ranking: ranking().slice().reverse(), need: {10: 10, 15: 15, 18: 18, 20: 20}, winning_ranks: [1, 20]}};
  state.algoSort = 'need20';
  assert.equal(state.sortedAlgorithms[0].name, 'cover_rank');
  assert.equal(state.shownAlgorithms.at(-1).name, 'full_history_cover');
  const drawn = nodes(render());
  const note = textOf(drawn.find(node => node.props && node.props.id === 'full-history-rank-note'));
  assert.match(note, /全部已开奖期重新拟合，只供观察/);
  assert.match(note, /样本内结果/);
  assert.match(note, /不替换主排序，也不改冻结号码池/);
  const row = drawn.find(node => node.props && node.props['data-ranked'] === 'full_history_cover');
  assert.equal(row.props['data-observational'], '1');
  assert.equal(textOf(nodes(row).find(node => node.props && node.props['data-hit'])).trim(), '80');
  assert.deepEqual(warnings.filter(item => !item.includes('withDirectives')), []);
});

test('forward and reverse alignment is a settled comparison and does not replace the ranking', () => {
  const {state, warnings, render} = page();
  state.panel = 'rank';
  state.issue = '2026304';
  state.overview = {issues: [{issue: '2026304', settled: true}, {issue: '2026305', settled: false}], report: {algorithms: {}}};
  const draw = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
  function place(winners) {
    const used = new Set(Object.values(winners));
    const rest = [];
    for (let n = 1; n <= 80; n += 1) if (!used.has(n)) rest.push(n);
    const row = [];
    let cursor = 0;
    for (let pos = 1; pos <= 80; pos += 1) row.push(winners[pos] == null ? rest[cursor++] : winners[pos]);
    return row;
  }
  state.view = {status: 'settled', data_cutoff: '2026303', draw_numbers: draw,
    frozen_fusion: {available: true, matches_recomputed: true},
    uniform_reference: {expected_prefix: {10: 38.57, 15: 57.86, 18: 69.43, 20: 77.14}},
    algorithms: [
      {name: 'fusion_adaptive', label: '自适应融合（线上主排序）', ranking: place({61: 5, 20: 30}), need: {20: 79}, winning_ranks: draw},
      {name: 'cover_rank', label: '全覆盖最小池排序（研究候选）', ranking: place({20: 5, 61: 30}), need: {20: 80}, winning_ranks: []},
    ],
    observational: {available: true, name: 'full_history_cover', label: '全历史拟合·全覆盖（仅观察）', observational: true,
      ranking: ranking(), need: {20: 20}, winning_ranks: draw}};
  assert.equal(state.fixedAlignColumn, 20);
  assert.equal(state.flipAlign.column, 20);
  assert.equal(state.flipAlign.mirror, 61);
  assert.equal(state.flipAlign.count, 1);
  assert.equal(JSON.stringify(state.flipAlign.numbers), '[5]');
  assert.equal(JSON.stringify(state.flipAlign.lines.map(line => [line.name, line.reversed, line.grouped, line.ranking[19]])),
    '[["fusion_adaptive",true,true,5],["cover_rank",false,true,5]]');
  state.rankSpan = 20;
  const drawn = nodes(render());
  const note = textOf(drawn.find(node => node.props && node.props.id === 'flip-alignment-note'));
  assert.match(note, /一次定死/);
  assert.match(note, /第20列是固定正反方向后/);
  assert.match(note, /开奖后只把命中号码标红/);
  assert.match(note, /不能当作下一期选号/);
  assert.match(note, /不替换主排序，也不改冻结号码池/);
  const card = drawn.find(node => node.props && node.props.id === 'flip-alignment');
  const kept = nodes(card).find(node => node.props && node.props['data-flip-row'] === 'fusion_adaptive');
  assert.equal(kept.props['data-flipped'], '1');
  assert.equal(kept.props['data-grouped'], '1');
  const cells = nodes(kept).filter(node => node.props && node.props['data-flip-rank']);
  assert.equal(cells.length, 80);
  assert.equal(textOf(cells[19]).trim(), '05');
  assert.equal(cells[19].props.class.includes('align'), true);
  assert.equal(cells[0].props.class.includes('align'), false);
  assert.equal(nodes(card).some(node => node.props && node.props['data-flip-row'] === 'full_history_cover'), false);
  assert.equal(drawn.filter(node => node.props && node.props['data-ranked']).length, 3);
  state.view = {status: 'pending', data_cutoff: '2026304', draw_numbers: null, frozen_fusion: {available: false},
    uniform_reference: state.view.uniform_reference, algorithms: state.view.algorithms};
  assert.equal(state.flipAlign.column, 20);
  assert.equal(JSON.stringify(state.flipAlign.lines.map(line => [line.name, line.reversed, line.grouped])),
    '[["fusion_adaptive",true,false],["cover_rank",false,false]]');
  const pending = nodes(render());
  assert.match(textOf(pending.find(node => node.props && node.props.id === 'flip-alignment-pending')), /开奖后只标红/);
  assert.equal(pending.some(node => node.props && node.props['data-flip-row'] === 'fusion_adaptive'), true);
  assert.deepEqual(warnings.filter(item => !item.includes('withDirectives')), []);
});

test('row order and reversal stack the same winning number in one column', () => {
  const {state, warnings, render} = page();
  state.panel = 'rank';
  state.issue = '2026304';
  state.overview = {issues: [{issue: '2026304', settled: true}, {issue: '2026305', settled: false}], report: {algorithms: {}}};
  const draw = [1, 2];
  function place(winners) {
    const used = new Set(Object.values(winners));
    const rest = [];
    for (let n = 1; n <= 80; n += 1) if (!used.has(n)) rest.push(n);
    const row = [];
    let cursor = 0;
    for (let pos = 1; pos <= 80; pos += 1) row.push(winners[pos] == null ? rest[cursor++] : winners[pos]);
    return row;
  }
  state.view = {status: 'settled', data_cutoff: '2026303', draw_numbers: draw,
    frozen_fusion: {available: false}, uniform_reference: {expected_prefix: {10: 38.57, 15: 57.86, 18: 69.43, 20: 77.14}},
    algorithms: [
      {name: 'weight_perturbed', label: '扰动权重融合', ranking: place({61: 2, 20: 9}), need: {20: 70}, winning_ranks: []},
      {name: 'fusion_adaptive', label: '自适应融合（线上主排序）', ranking: place({61: 1, 20: 8}), need: {20: 79}, winning_ranks: []},
      {name: 'cover_rank', label: '全覆盖最小池排序（研究候选）', ranking: place({20: 3, 61: 7}), need: {20: 80}, winning_ranks: []},
    ],
    observational: {available: true, name: 'full_history_cover', label: '全历史拟合·全覆盖（仅观察）', observational: true,
      ranking: ranking(), need: {20: 20}, winning_ranks: draw}};
  state.algoSort = 'need20';
  assert.equal(state.repeatAlign.column, 20);
  assert.equal(state.repeatAlign.mirror, 61);
  assert.equal(JSON.stringify(state.repeatAlign.numbers), '[1,2]');
  assert.equal(JSON.stringify(state.repeatAlign.lines.map(line => [line.name, line.reversed, line.grouped, line.ranking[19]])),
    '[["fusion_adaptive",true,true,1],["weight_perturbed",true,true,2],["cover_rank",false,false,3]]');
  assert.equal(JSON.stringify(state.flipAlign.lines.map(line => line.name)),
    '["weight_perturbed","fusion_adaptive","cover_rank"]');
  const drawn = nodes(render());
  const note = textOf(drawn.find(node => node.props && node.props.id === 'repeat-alignment-note'));
  assert.match(note, /一次定死/);
  assert.match(note, /开奖后不改顺序/);
  assert.match(note, /不能当作下一期选号/);
  assert.match(note, /不替换主排序，也不改冻结号码池/);
  const card = drawn.find(node => node.props && node.props.id === 'repeat-alignment');
  const rows = nodes(card).filter(node => node.props && node.props['data-repeat-row']);
  assert.deepEqual(rows.map(node => node.props['data-repeat-row']), ['fusion_adaptive', 'weight_perturbed', 'cover_rank']);
  assert.equal(rows[0].props['data-grouped'], '1');
  assert.equal(rows[0].props['data-flipped'], '1');
  assert.equal(rows[1].props['data-flipped'], '1');
  assert.equal(rows[2].props['data-grouped'], '0');
  const cells = nodes(rows[0]).filter(node => node.props && node.props['data-repeat-rank']);
  assert.equal(cells.length, 80);
  assert.equal(textOf(cells[19]).trim(), '01');
  assert.equal(cells[19].props.class.includes('align'), true);
  const locked = state.repeatAlign.lines.map(line => [line.name, line.reversed, line.ranking[19]]);
  state.view = {...state.view, draw_numbers: [8]};
  assert.equal(state.repeatAlign.column, 20);
  assert.equal(JSON.stringify(state.repeatAlign.lines.map(line => [line.name, line.reversed, line.ranking[19]])), JSON.stringify(locked));
  assert.equal(state.repeatAlign.lines.every(line => line.grouped === false), true);
  assert.equal(nodes(card).some(node => node.props && node.props['data-repeat-row'] === 'full_history_cover'), false);
  state.view = {status: 'pending', data_cutoff: '2026304', draw_numbers: null, frozen_fusion: {available: false},
    uniform_reference: state.view.uniform_reference, algorithms: state.view.algorithms};
  assert.equal(state.repeatAlign.column, 20);
  assert.equal(JSON.stringify(state.repeatAlign.lines.map(line => [line.name, line.reversed])),
    '[["fusion_adaptive",true],["weight_perturbed",true],["cover_rank",false]]');
  const pending = nodes(render());
  assert.match(textOf(pending.find(node => node.props && node.props.id === 'repeat-alignment-pending')), /开奖后只标红/);
  assert.equal(pending.some(node => node.props && node.props['data-repeat-row'] === 'fusion_adaptive'), true);
  assert.deepEqual(warnings.filter(item => !item.includes('withDirectives')), []);
});

test('each settled issue marks its own best forward column without reordering', () => {
  const {state, warnings, render} = page();
  state.panel = 'rank';
  state.issue = '2026305';
  state.overview = {issues: [{issue: '2026305', settled: true}, {issue: '2026306', settled: false}], report: {algorithms: {}}};
  function place(winners) {
    const used = new Set(Object.values(winners));
    const rest = [];
    for (let n = 1; n <= 80; n += 1) if (!used.has(n)) rest.push(n);
    const row = [];
    let cursor = 0;
    for (let pos = 1; pos <= 80; pos += 1) row.push(winners[pos] == null ? rest[cursor++] : winners[pos]);
    return row;
  }
  state.view = {status: 'settled', data_cutoff: '2026304', draw_numbers: [1, 2],
    frozen_fusion: {available: false}, uniform_reference: {expected_prefix: {10: 38.57, 15: 57.86, 18: 69.43, 20: 77.14}},
    algorithms: [
      {name: 'weight_perturbed', label: '扰动权重融合', ranking: place({5: 1, 6: 2}), need: {20: 70}, winning_ranks: []},
      {name: 'fusion_adaptive', label: '自适应融合（线上主排序）', ranking: place({5: 2, 6: 1, 3: 1}), need: {20: 79}, winning_ranks: []},
      {name: 'cover_rank', label: '全覆盖最小池排序（研究候选）', ranking: place({5: 9, 6: 9}), need: {20: 80}, winning_ranks: []},
    ],
    observational: {available: true, name: 'full_history_cover', label: '全历史拟合·全覆盖（仅观察）', observational: true,
      ranking: place({3: 2}), need: {20: 20}, winning_ranks: [1, 2]}};
  state.algoSort = 'need20';
  assert.equal(state.issueBest.column, 5);
  assert.equal(state.issueBest.count, 2);
  assert.equal(state.issueBest.grouped, 2);
  assert.equal(state.issueBest.tied, 2);
  assert.equal(JSON.stringify(state.issueBest.numbers), '[1,2]');
  assert.equal(JSON.stringify(state.issueBest.lines.map(line => [line.name, line.grouped, line.shown])),
    '[["weight_perturbed",true,1],["fusion_adaptive",true,2],["cover_rank",false,9]]');
  const drawn = nodes(render());
  const note = textOf(drawn.find(node => node.props && node.props.id === 'issue-best-note'));
  assert.match(note, /不倒转，也不调整算法上下位置/);
  assert.match(note, /不能当作下一期选号/);
  assert.match(note, /不替换主排序，也不改冻结号码池/);
  assert.match(textOf(drawn.find(node => node.props && node.props.id === 'issue-best-summary')), /另有 1 列的不同开奖号同样多/);
  const card = drawn.find(node => node.props && node.props.id === 'issue-best');
  const rows = nodes(card).filter(node => node.props && node.props['data-best-row']);
  assert.deepEqual(rows.map(node => node.props['data-best-row']), ['weight_perturbed', 'fusion_adaptive', 'cover_rank']);
  assert.equal(rows[0].props['data-best-hit'], '1');
  assert.equal(rows.every(node => node.props['data-flipped'] == null), true);
  const cells = nodes(rows[0]).filter(node => node.props && node.props['data-best-rank']);
  assert.equal(textOf(cells[4]).trim(), '01');
  assert.equal(cells[4].props.class.includes('align'), true);
  assert.equal(nodes(card).some(node => node.props && node.props['data-best-row'] === 'full_history_cover'), false);
  state.view = {status: 'pending', data_cutoff: '2026305', draw_numbers: null, frozen_fusion: {available: false},
    uniform_reference: state.view.uniform_reference, algorithms: state.view.algorithms};
  assert.equal(state.issueBest, null);
  const pending = nodes(render());
  assert.match(textOf(pending.find(node => node.props && node.props.id === 'issue-best-pending')), /还没有开奖号可用来算本期最优列/);
  assert.equal(pending.some(node => node.props && node.props['data-best-row']), false);
  assert.deepEqual(warnings.filter(item => !item.includes('withDirectives')), []);
});
