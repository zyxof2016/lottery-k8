const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync('src/web/static/pools.html','utf8');

function state(fetchImpl){
  let options;
  const context=vm.createContext({console,URLSearchParams,location:{search:''},history:{replaceState:()=>{}},
    fetch:fetchImpl,setTimeout:fn=>fn(),
    Vue:{createApp:value=>{options=value;return {mount:()=>{}}}}});
  vm.runInContext(html.match(/<script>\s*(Vue\.createApp[\s\S]*?)<\/script>/)[1],context);
  const s=options.data();
  for(const [key,fn] of Object.entries(options.methods))s[key]=fn.bind(s);
  for(const [key,fn] of Object.entries(options.computed))Object.defineProperty(s,key,{get:()=>fn.call(s)});
  return s;
}
const order=Array.from({length:80},(_,i)=>i+1);
function view(issue='2030001',status='pending'){
  const pool=(size,numbers)=>({size,numbers,hits:null,covers_target:null,calibration_periods:120,calibration_cutoff:'2026351'});
  return {issue,status,data_cutoff:'2026351',draw_numbers:status==='settled'?order.slice(0,20):null,
    minimum_pool_settings:{target:5,reference_coverage:.5,pool_limit:20},
    algorithms:[{name:'fusion_adaptive',label:'原融合',ranking:order,need:{20:20},minimum_pool:{
      original:pool(20,order.slice(0,20)),candidate:pool(18,order.slice().reverse().slice(0,18)),
      candidate_ranking:order.slice().reverse(),candidate_need:status==='settled'?{20:80}:null,
      gate:{historical_pass:false,default_replacement_allowed:false}}}]};
}

test('candidate selection uses the actual candidate rank without modifying the parent or frozen pools',()=>{
  const s=state();s.view=view();s.pools=[{name:'frozen',unique_numbers:[1,2,3]}];
  const saved=JSON.stringify(s.view.algorithms[0].ranking),frozen=JSON.stringify(s.pools);
  assert.equal(s.rankingSource,'original');assert.equal(s.balls[0].number,1);
  s.rankingSource='candidate';assert.equal(s.balls[0].number,80);
  s.applyMinimumPool();assert.equal(s.prefix,18);
  assert.equal(JSON.stringify(s.view.algorithms[0].ranking),saved);assert.equal(JSON.stringify(s.pools),frozen);
  assert.equal(s.currentMinimumPool.hits,null);assert.equal(s.displayNeed(s.selected),null);
});

test('requests carry the exact target and reference level and reject stale candidate responses',async()=>{
  const s=state(),pending=[];s.issue='2030001';s.minimumTarget=18;s.minimumCoverage=.5;
  s.read=url=>new Promise(resolve=>pending.push({url,resolve}));s.loadPools=()=>{};
  const first=s.load();s.minimumTarget=15;s.minimumCoverage=.9;const second=s.load();
  assert.match(pending[0].url,/minimum_target=18&minimum_coverage=0.5/);
  assert.match(pending[1].url,/minimum_target=15&minimum_coverage=0.9/);
  assert.match(pending[1].url,/pool_limit=20/);
  const latest=view();latest.minimum_pool_settings={target:15,reference_coverage:.9};
  pending[1].resolve(latest);await second;pending[0].resolve(view());await first;
  assert.equal(s.view.minimum_pool_settings.target,15);assert.equal(s.view.minimum_pool_settings.reference_coverage,.9);
});

test('a failed request clears the previous period rather than showing its pool under new settings',async()=>{
  const s=state();s.view=view();s.issue='2030002';s.loadPools=()=>{};
  s.read=async()=>{throw Error('无法读取候选')};await s.load();
  assert.equal(s.view,null);assert.match(s.error,/无法读取候选/);assert.equal(s.busy,false);
});

test('legacy responses preserve original ordering when no minimum-pool candidate exists',()=>{
  const s=state();s.view=view('2030001','settled');delete s.view.algorithms[0].minimum_pool;
  s.rankingSource='candidate';assert.deepEqual(Array.from(s.displayRanking(s.selected)),order);
  assert.equal(s.currentMinimumPool,undefined);assert.equal(s.topHits(s.selected),20);
});

test('issue and frozen-pool reads share one calculation channel',async()=>{
  const calls=[],pending=[];let active=0,maximum=0;
  const s=state(url=>new Promise(resolve=>{calls.push(url);maximum=Math.max(maximum,++active);
    pending.push(()=>{active--;resolve({ok:true,status:200,json:async()=>({url})})});}));
  const first=s.read('/issue'),second=s.read('/frozen');await new Promise(setImmediate);
  assert.deepEqual(calls,['/issue']);pending.shift()();await first;await new Promise(setImmediate);
  assert.deepEqual(calls,['/issue','/frozen']);pending.shift()();await second;
  assert.equal(maximum,1);
});

test('busy responses retry without releasing the shared channel',async()=>{
  let calls=0;
  const s=state(async()=>++calls<3?{ok:false,status:503,json:async()=>({detail:'忙碌'})}:
    {ok:true,status:200,json:async()=>({ready:true})});
  assert.equal((await s.read('/issue')).ready,true);assert.equal(calls,3);
});

test('a failed response cannot poison later reads',async()=>{
  let calls=0;
  const s=state(async()=>++calls===1?{ok:true,status:200,json:async()=>{throw Error('bad JSON')}}:
    {ok:true,status:200,json:async()=>({ready:true})});
  await assert.rejects(s.read('/bad'),/无效JSON/);
  assert.equal((await s.read('/next')).ready,true);
});

test('the real Vue compiler accepts the minimum-pool page and all current template expressions',()=>{
  const context=vm.createContext({console});context.window=context;
  vm.runInContext(fs.readFileSync('src/web/static/vendor/vue-3.5.24.js','utf8'),context);
  const template=html.slice(html.indexOf('<main id="app"'),html.indexOf('\n<script>\nVue.createApp'));
  const decodeEntities=s=>s.replace(/&(amp|lt|gt|quot|apos|times);/g,(_,k)=>({amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",times:'×'}[k]));
  assert.equal(typeof context.Vue.compile(template,{decodeEntities}),'function');
});
