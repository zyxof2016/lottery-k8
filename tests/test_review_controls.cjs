const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function setup() {
  const urls = [], nodes = new Map();
  const context = vm.createContext({URLSearchParams, Promise,
    location: {search: '', hash: ''}, history: {replaceState: (_a, _b, url) => urls.push(url)},
    Vue: {nextTick: async () => {}}, document: {getElementById: id => nodes.get(id)},
    navigator: {clipboard: {writeText: async () => {}}}});
  for (const file of ['review_common.js', 'review_controls.js', 'research_reports.js']) {
    vm.runInContext(fs.readFileSync(require.resolve('../src/web/static/' + file), 'utf8'), context);
  }
  const state = {index: {issues: []}, data: {}, issue: '', archive: '', seq: 0, busy: false};
  for (const mixin of [context.ReviewCommonMixin, context.ReviewControlsMixin, context.ResearchReportsMixin]) {
    Object.assign(state, mixin.data?.() || {});
    for (const [name, method] of Object.entries(mixin.methods)) state[name] = method.bind(state);
    for (const [name, getter] of Object.entries(mixin.computed || {})) Object.defineProperty(state, name, {get: () => getter.call(state)});
  }
  Object.assign(state, {strategyName: n => ({model: '融合模型', uniform: '均匀对照'}[n] || n), nums: ns => ns.join(' ')});
  state.loadIssue = state.loadReviewIssue;
  return {state, context, urls, nodes};
}
const deferred = () => {let resolve, reject;const promise = new Promise((a,b) => {resolve=a;reject=b});return {promise,resolve,reject};};

test('pool size search does not confuse 20 numbers with the year in every archive label', () => {
  const mixin = require('../src/web/static/pool_intersection.js').vueMixin();
  const poolChoices = [20,30,40].map(size => ({label: '2026280 · 模型 · '+size+'号', source: {strategy: 'model:'+size}, numbers: Array(size).fill(1)}));
  const filter = query => mixin.computed.filteredPoolChoices.call({poolSearch: query, poolChoices});
  assert.deepEqual(filter('20').map(p=>p.numbers.length), [20]);
  assert.deepEqual(filter('2026280').map(p=>p.numbers.length), [20,30,40]);
});

test('strategy name and cost filters compose without reordering or changing archives', () => {
  const {state} = setup();
  state.data = {strategies: [{name: 'model', cost: 8}, {name: 'uniform', cost: 4}, {name: 'model-large', cost: 20}]};
  state.strategySearch = '均匀';state.strategyMaxCost = 8;
  assert.deepEqual(Array.from(state.filteredStrategies, s => s.name), ['uniform']);
  state.strategyMaxCost = 2;assert.equal(state.filteredStrategies.length, 0);
  assert.equal(state.data.strategies.length, 3);
  state.strategySearch = '';state.strategyMaxCost = 0;
  state.data.strategies = Array.from({length: 30}, (_, i) => ({name: String(i), cost: 4}));
  assert.equal(state.visibleStrategies.length, 12);state.strategyShowAll = true;assert.equal(state.visibleStrategies.length, 30);
});

test('late issue response cannot replace the latest selected issue or its URL', async () => {
  const {state, urls} = setup(), first = deferred(), second = deferred();
  state.read = url => url.includes('2026280') ? first.promise : second.promise;
  state.issue = '2026280';const a = state.loadIssue();
  state.issue = '2026281';const b = state.loadIssue();
  second.resolve({issue: '2026281', archive_id: 'daily', strategy: 'model'});await b;
  first.resolve({issue: '2026280', archive_id: 'daily', strategy: 'uniform'});await a;
  assert.equal(state.data.issue, '2026281');assert.equal(urls.length, 1);assert.match(urls[0], /issue=2026281/);
});

test('failure clears the previous issue rather than showing it under the new selection', async () => {
  const {state} = setup();state.data = {issue: '2026280'};state.issue = '2026281';
  state.archive = 'interactive:previous-issue';
  state.read = async () => {throw new Error('离线')};await state.loadIssue();
  assert.equal(state.data.issue, undefined);assert.match(state.error, /2026281.*离线/);assert.equal(state.busy, false);
  assert.equal(state.archive, ''); // Retry must not request an archive belonging to the old issue.
});

test('refresh reads only the issue index and the selected archive', async () => {
  const {state} = setup();const urls = [];
  state.read = async url => {urls.push(url);return url.endsWith('/issues') ? {issues: [{issue: '2026281'}]} : {issue: '2026281', archive_id: 'daily', strategy: 'model'}};
  await state.refreshReviews();assert.equal(state.data.issue, '2026281');assert.equal(state.busy, false);
  assert.deepEqual(urls, ['/api/recommendations/issues', '/api/recommendations/issues/2026281?']);
});

test('refresh index arriving after a new issue request cannot clear its loading state', async () => {
  const {state} = setup(), index = deferred(), archive = deferred();
  state.read = url => url.endsWith('/issues') ? index.promise : archive.promise;
  const refresh = state.refreshReviews();state.issue = '2026280';const load = state.loadIssue();
  index.resolve({issues: [{issue: '2026281'}]});await refresh;
  assert.equal(state.busy, true);archive.resolve({issue: '2026280', archive_id: 'daily', strategy: 'model'});await load;
  assert.equal(state.busy, false);assert.equal(state.data.issue, '2026280');
});

test('historical loads share one request set, retain successful reports and support retry', async () => {
  const {state} = setup(), wait = deferred();let count = 0;
  state.read = async url => {count++;await wait.promise;if(url.endsWith('rank-focus')) throw Error('failed');return {available: true}};
  const a = state.loadHistoricalReports(), b = state.loadHistoricalReports();assert.equal(a,b);wait.resolve();await a;
  assert.equal(count, 5);assert.equal(state.historicalLoaded, false);assert.equal(state.historicalErrors.length,1);assert.equal(state.crossReport.available,true);
  state.read = async () => ({available: true});await state.loadHistoricalReports();assert.equal(state.historicalLoaded,true);assert.equal(state.historicalErrors.length,0);
});

test('research deep link opens the enclosing disclosure after reports load', async () => {
  const {state, context, nodes} = setup();let scrolled=false;
  const group={tagName:'DETAILS',open:false,parentElement:null};nodes.set('research-reports',group);
  context.location.hash = '#pool11-coverage-report';
  state.read = async () => {nodes.set('pool11-coverage-report',{tagName:'SECTION',parentElement:group,scrollIntoView:()=>{scrolled=true}});return {available:true}};
  await state.loadHistoricalReports();await state.followResearchAnchor();
  assert.equal(group.open,true);assert.equal(scrolled,true);assert.equal(state.historicalLoaded,true);
});

test('old review bookmarks for moved sections go to the page that now holds them', async () => {
  const {state, context} = setup();const moved = context.ReviewControlsMixin.movedAnchor;
  assert.equal(moved('jackpot-trial'), '/trials#jackpot-trial');assert.equal(moved('compound11-live'), '/trials#compound11-live');
  assert.equal(moved('live-budget-increments'), '/trials#live-budget-increments');assert.equal(moved('prospective-review'), '/trials#prospective-review');
  assert.equal(moved('pool11-trial'), '/trials#pool11-trial');assert.equal(moved('pool11-coverage-report'), '/research#pool11-coverage-report');
  assert.equal(moved('coverage-targets'), '/research#coverage-targets');assert.equal(moved('concentration-compare'), '/research#concentration-compare');
  assert.equal(moved('rank-quality', '2026281'), '/pools?issue=2026281');
  for (const id of ['ticket-review', 'pool-intersection', 'fusion-ranking', 'issued-budget-curve', 'cross-pool-current']) assert.equal(moved(id), null);
  let replaced = null;context.location.replace = url => {replaced = url};context.location.hash = '#jackpot-trial';
  await state.followReviewAnchor();assert.equal(replaced, '/trials#jackpot-trial');
});

test('clipboard denial gives a visible fallback and successful copy contains only numbers', async () => {
  const {state, context} = setup();context.navigator.clipboard.writeText = async () => {throw Error('denied')};
  await state.copyReviewNumbers([1,2]);assert.match(state.reviewNotice,/直接选中/);
  let actual;context.navigator.clipboard.writeText = async text => {actual=text};await state.copyReviewNumbers([1,2],'交集');
  assert.equal(actual,'1 2');assert.match(state.reviewNotice,/交集.*2个/);
});

test('archive and report reads share the single server calculation channel', async () => {
  const {state, context} = setup(), first = deferred();
  const calls = [];let active = 0, maximum = 0;
  context.fetch = async url => {
    calls.push(url);active++;maximum = Math.max(maximum, active);
    try {
      if (active > 1) return {ok:false,json:async()=>({detail:'计算任务正在运行，请稍后重试'})};
      if (calls.length === 1) await first.promise;
      return {ok:true,json:async()=>({url})};
    } finally { active--; }
  };
  const urls = ['/api/recommendations/live-review', '/api/recommendations/issues/2026286',
    '/api/recommendations/prospective-review'];
  const reads = urls.map(url => state.read(url));
  await Promise.resolve();assert.deepEqual(calls, urls.slice(0,1));
  first.resolve();const result = await Promise.all(reads);
  assert.equal(maximum,1);assert.deepEqual(calls,urls);
  assert.deepEqual(result.map(r=>r.url),urls);
});

test('failed HTTP, JSON and network reads reject individually and the next read still runs', async () => {
  const {state, context} = setup();let calls = 0;
  context.fetch = async () => {
    calls++;
    if (calls === 1) throw Error('离线');
    if (calls === 2) return {ok:false,json:async()=>({detail:'档案校验失败'})};
    if (calls === 3) return {ok:true,json:async()=>{throw Error('无效 JSON')}};
    return {ok:true,json:async()=>({available:true})};
  };
  const result = await Promise.allSettled(Array.from({length:4},()=>state.read('/api/recommendations/test')));
  assert.deepEqual(result.map(r=>r.status),['rejected','rejected','rejected','fulfilled']);
  assert.match(result[0].reason.message,/离线/);assert.match(result[1].reason.message,/档案校验失败/);
  assert.match(result[2].reason.message,/无效 JSON/);assert.equal(result[3].value.available,true);
  assert.equal(calls,4);
});

test('opening historical reports keeps at most one report in flight', async () => {
  const {state} = setup();let active = 0, maximum = 0;
  state.read = async () => {
    active++;maximum = Math.max(maximum,active);
    try {
      if (active > 1) throw Error('计算任务正在运行，请稍后重试');
      await Promise.resolve();return {available:true};
    } finally { active--; }
  };
  await state.loadHistoricalReports();
  assert.equal(maximum,1);assert.equal(state.historicalErrors.length,0);assert.equal(state.historicalLoaded,true);
});
