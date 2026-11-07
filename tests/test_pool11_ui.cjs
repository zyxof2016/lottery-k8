const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const PAGES = {
  reviews: {scripts: ['review_common','pool_intersection','review_controls'], root: '<main id="app"', end: '</main>'},
  trials: {scripts: ['review_common','pool_intersection','live_review','prospective_review'], root: '<main id="app"', end: '</main>'},
  research: {scripts: ['review_common','coverage_targets','research_reports'], root: '<div id="reports"', end: '<h2>运行新的滚动'},
};

function page(name) {
  const warnings = [], context = vm.createContext({
    console: {warn: (...x) => warnings.push(x.join(' ')), error: (...x) => warnings.push(x.join(' ')), info: () => {}},
    URLSearchParams, location: {search: '', hash: ''}, navigator: {},
    localStorage: {getItem: () => null}, sessionStorage: {getItem: () => null},
  });
  context.window = context;
  vm.runInContext(fs.readFileSync('src/web/static/vendor/vue-3.5.24.js','utf8'),context);
  const Vue = context.Vue; let options;
  context.Vue = {...Vue,createApp: value => {options = value; return {mount: () => {}}}};
  const spec = PAGES[name];
  for (const script of spec.scripts) vm.runInContext(fs.readFileSync('src/web/static/'+script+'.js','utf8'),context);
  const html = fs.readFileSync('src/web/static/'+name+'.html','utf8');
  vm.runInContext(html.match(/<script>\s*(Vue\.createApp[\s\S]*?)<\/script>/)[1],context);
  const layers = [...options.mixins,options], state = {};
  for (const layer of layers) Object.assign(state,layer.data?.call(state)||{});
  for (const layer of layers) for (const [name,fn] of Object.entries(layer.methods||{})) state[name] = fn.bind(state);
  for (const layer of layers) for (const [name,fn] of Object.entries(layer.computed||{})) {
    Object.defineProperty(state,name,{configurable:true,get:() => typeof fn === 'function' ? fn.call(state) : fn.get.call(state)});
  }
  const template = html.slice(html.indexOf(spec.root),html.indexOf(spec.end));
  const decodeEntities = raw => raw.replace(/&(amp|lt|gt|quot|apos|times);/g,
    (_,x) => ({amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",times:'×'}[x]));
  const render = Vue.compile(template,{decodeEntities});
  return {state, warnings, render: () => render.call(state,state,[])};
}

function nodes(value, result=[]) {
  if (Array.isArray(value)) for (const node of value) nodes(node,result);
  else if (value && typeof value === 'object') {
    result.push(value); if (Array.isArray(value.children)) nodes(value.children,result);
  }
  return result;
}

test('real report renders both baselines before five candidates, coverage and cash separately',() => {
  const {state,warnings,render} = page('research');
  const report = JSON.parse(fs.readFileSync('src/web/static/research/pool11-coverage-v1.json','utf8'));
  state.pool11Report = {available:true,...report};
  const card = nodes(render()).find(n => n.props?.id === 'pool11-coverage-report');
  assert.ok(card);
  assert.deepEqual(Array.from(state.pool11Strategies,s => s.name),
    [...report.payload.protocol.baselines,...report.payload.protocol.candidates]);
  const text = nodes(card).filter(n => typeof n.children === 'string').map(n => n.children).join(' ');
  assert.match(text,/没有候选通过覆盖提升门槛/);
  assert.match(text,/2007/); assert.match(text,/13.75%/); assert.match(text,/末400期/);
  assert.match(text,/固定奖达到22元另计为回本/);
  assert.match(text,/2\.733/); assert.match(text,/2\.777/);
  assert.match(text,/不是未触碰的验证集/);
  assert.deepEqual(warnings.filter(w => !w.includes('withDirectives')),[]);
});

test('missing report renders the research page without an invented coverage result',() => {
  const {state,render} = page('research');
  assert.equal(state.pool11Strategies.length,0);
  assert.equal(nodes(render()).some(n => n.props?.id === 'pool11-coverage-report'),false);
});

function monitorFixture() {
  const empty={periods:0,prize_complete_periods:0,mean_hits:null,break_even_periods:0,
    profitable_periods:0,break_even_rate:null,net_profit:null,pending_periods:0};
  return {note:'只统计实际日档案；缺失不按零分计入',baseline:{...empty,periods:1,
    prize_complete_periods:1,mean_hits:2,break_even_rate:0,net_profit:-22},
    return_allocation:{...empty},paired:{periods:0},rows:[{issue:'2026287',status:'settled',
      eligible_for_aggregate:true,raw_file:'/original.json',exclusion_reasons:[],
      same_pool_same_budget:null,return_allocation:null,
      baseline:{hits:2,total_prize:0,net_profit:-22,covered_winners:[67,79],
        pool_numbers:[4,6,12,13,31,53,62,65,67,79,80],ticket_groups:[]}}]};
}

test('actual eleven-number view distinguishes missing publication from a zero-prize result',() => {
  const {state,warnings,render}=page('trials');
  state.liveReport={rows:[],strategies:[],comparisons:[],budget_steps:[],compound11_monitor:monitorFixture()};
  const card=nodes(render()).find(n=>n.props?.id==='compound11-live');assert.ok(card);
  const text=nodes(card).filter(n=>typeof n.children==='string').map(n=>n.children).join(' ');
  assert.match(text,/2026287/);assert.match(text,/67 79/);assert.match(text,/¥-22\.00/);
  assert.match(text,/日档案未包含/);assert.match(text,/尚无可统计的共同已开奖期/);
  assert.equal(state.strategyName('preset:compound11_return'),'11号池回本组票（8＋1＋1＋1倍）');
  assert.deepEqual(warnings.filter(w=>!w.includes('withDirectives')),[]);
});

test('pending actual multiplier groups render eight copies without counting a recovery',() => {
  const {state,render}=page('trials'),monitor=monitorFixture();
  const row=monitor.rows[0];row.issue='2026289';row.status='pending';row.eligible_for_aggregate=false;
  row.same_pool_same_budget=true;
  row.baseline={...row.baseline,hits:null,total_prize:null,net_profit:null,covered_winners:null};
  row.return_allocation={...row.baseline,ticket_groups:[8,1,1,1].map((multiple,i)=>({
    multiple,cost:2*multiple,numbers:Array.from({length:11},(_,j)=>j+1).filter(n=>n!==i+1)}))};
  monitor.return_allocation.pending_periods=1;
  state.liveReport={rows:[],strategies:[],comparisons:[],budget_steps:[],compound11_monitor:monitor};
  const card=nodes(render()).find(n=>n.props?.id==='compound11-live');
  const text=nodes(card).filter(n=>typeof n.children==='string').map(n=>n.children).join(' ');
  assert.match(text,/2026289 · 待开奖/);assert.match(text,/8倍 · ¥16\.00/);
  assert.equal((text.match(/1倍 · ¥2\.00/g)||[]).length,3);
  assert.match(text,/尚无可统计的共同已开奖期/);
});

test('single-issue review renders the archive without moved trial or research sections',() => {
  const {state,warnings,render}=page('reviews');
  state.index={issues:[{issue:'2026290',status:'settled',draw_date:'2026-10-30',archives:1}]};
  state.issue='2026290';
  state.data={issue:'2026290',archive_id:'daily',strategy:'fusion_adaptive',draw_numbers:Array.from({length:20},(_,i)=>i+1),
    provenance:{kind:'daily'},sources:[{id:'daily',kind:'daily'}],
    strategies:[{name:'fusion_adaptive',bets:2,cost:4,coverage_count:3,unique_numbers:[1,2,4],covered_winner_count:2}],
    detail:{summary:{bets:2,cost:4,unique_numbers:[1,2,4]},tickets:[],numbers:[]}};
  const all=nodes(render()),ids=new Set(all.map(n=>n.props?.id).filter(Boolean));
  for (const id of ['current-review','ticket-section','strategy-comparison','more-diagnostics','pool-intersection','rank-quality-moved']) assert.ok(ids.has(id),id);
  for (const id of ['live-review','jackpot-trial','pool11-trial','prospective-review','coverage-targets','research-reports','rank-quality']) assert.equal(ids.has(id),false,id);
  const link=all.find(n=>n.props?.id==='rank-quality-moved');
  assert.ok(nodes(link).some(n=>n.props?.href==='/pools?issue=2026290'));
  assert.deepEqual(warnings.filter(w=>!w.includes('withDirectives')),[]);
});
