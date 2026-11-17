const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('src/web/static/index.html','utf8');
function setup() {
  let options, copied = '';const calls = [];
  const context = vm.createContext({console, setTimeout:()=>{},
    navigator:{clipboard:{writeText:async text=>{copied=text}}},
    authFetch:async (url, request)=>{calls.push({url,payload:JSON.parse(request.body)});return {json:async()=>({success:true,plan:{issue:'2030001'}})}},
    Vue:{createApp: value=>{options=value;return {mount:()=>{}}},ref:value=>({value}),reactive:value=>value,
      computed:get=>({get value(){return get()}}),onMounted:()=>{}}});
  vm.runInContext(html.match(/<script>\s*(const \{ createApp[\s\S]*?)<\/script>/)[1],context);
  return {state:options.setup(),calls,copied:()=>copied};
}

test('the 11-number compound preset and copy text keep the full compound pool',async()=>{
  const {state,calls,copied}=setup();state.genForm.issue='2030001';
  state.applyPreset('pick10_comp11');await new Promise(setImmediate);
  assert.equal(calls[0].payload.mode,'compound');assert.equal(calls[0].payload.pool_size,11);
  assert.equal(calls[0].payload.pick_n,10);
  state.currentPlan.value={issue:'2030001',pick_n:10,cost:22,bet_count:11,rationale:'11码复式',
    compound_numbers:Array.from({length:11},(_,n)=>n+1),tickets:[[1,2,3,4,5,6,7,8,9,10]]};
  state.copyPlanText();await new Promise(setImmediate);
  assert.match(copied(),/复式号码: 01 02 03 04 05 06 07 08 09 10 11/);assert.match(copied(),/金额: 22 元/);
});

test('all full compound presets respect the chosen fixed or per-issue number mode',async()=>{
  for(const mode of ['fixed','per_issue']){
    const {state,calls}=setup();state.genForm.issue='2030001';state.genForm.number_mode=mode;
    for(const preset of ['pick9_comp10','pick9_comp11','pick10_comp11']){
      state.applyPreset(preset);await new Promise(setImmediate);
    }
    assert.deepEqual(calls.map(c=>[c.payload.pick_n,c.payload.pool_size,c.payload.number_mode]),
      [[9,10,mode],[9,11,mode],[10,11,mode]]);
  }
});

test('compound replay carries the displayed pool size, play and number mode',async()=>{
  const {state,calls}=setup();
  state.currentPlan.value={pick_n:9,mode:'compound',number_mode:'per_issue',compound_numbers:[1,2,3,4,5,6,7,8,9,10]};
  await state.backtestCurrentCompound();
  assert.equal(state.currentTab.value,'backtest');
  assert.equal(calls[0].url,'/api/backtest/custom');
  assert.equal(calls[0].payload.pick_n,9);
  assert.equal(calls[0].payload.pool_size,10);
  assert.equal(calls[0].payload.mode,'compound');
  assert.equal(calls[0].payload.number_mode,'per_issue');
});

test('the real Vue compiler accepts the generator page template',()=>{
  const context=vm.createContext({console});context.window=context;
  vm.runInContext(fs.readFileSync('src/web/static/vendor/vue-3.5.24.js','utf8'),context);
  const template=html.slice(html.indexOf('<div id="app"'),html.indexOf('\n  <script src="/static/auth.js">'));
  const decodeEntities=s=>s.replace(/&(amp|lt|gt|quot|apos|times);/g,(_,k)=>({amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",times:'×'}[k]));
  assert.equal(typeof context.Vue.compile(template,{decodeEntities}),'function');
});
