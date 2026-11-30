const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync('src/web/static/index.html','utf8');

function setup(){
  const calls=[];let state;
  const context=vm.createContext({console,setTimeout:()=>{},
    Vue:{ref:value=>({value}),reactive:value=>value,computed:fn=>({get value(){return fn()}}),onMounted:()=>{},
      createApp:options=>({mount:()=>{state=options.setup()}})},
    fetch:async(url,options)=>{calls.push({url,body:JSON.parse(options.body)});
      return {json:async()=>({success:true,plan:{},report:{}})}}});
  vm.runInContext(html.match(/<script>\s*(const \{ createApp[\s\S]*?)<\/script>/)[1],context);
  return {state,calls};
}

test('retired generation options cannot send a research request from the home page',async()=>{
  const {state:s,calls}=setup();
  assert.doesNotMatch(html,/prize_pool_v1|plan-selection-method|optimizationLoading/);
  await s.applyPreset('pick9_comp11');
  await s.applyPreset('small_prize_3');
  assert.equal(calls.length,0);
  await s.applyPreset('pick10_comp11');
  assert.equal(calls.length,1);
  assert.equal(calls[0].body.mode,'compound');
  assert.equal(calls[0].body.pool_size,11);
  assert.equal('selection_method' in calls[0].body,false);
});
