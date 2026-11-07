const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const {vueMixin}=require('../src/web/static/pool_intersection.js');
const daily=(issue='2026288')=>({issue,archive_id:'daily',provenance:{kind:'daily',sha256:'daily-'+issue},
  sources:[{id:'daily'}],strategies:[{name:'fusion',unique_numbers:[1,2,3]},{name:'compound',unique_numbers:[2,3,4]}]});
const manual=(issue='2026288',hasDaily=true)=>({issue,archive_id:'interactive:actual',provenance:{kind:'interactive',sha256:'manual-'+issue},
  sources:[...(hasDaily?[{id:'daily'}]:[]),{id:'interactive:actual'}],strategies:[{name:'manual',unique_numbers:[3,4,5]}]});
function page(){
 const mixin=vueMixin(),state={...mixin.data(),data:{},sourceName:k=>k,strategyName:k=>k};
 for(const [name,fn] of Object.entries(mixin.methods))state[name]=fn.bind(state);
 for(const [name,fn] of Object.entries(mixin.computed))Object.defineProperty(state,name,{get:(typeof fn==='function'?fn:fn.get).bind(state)});
 return state;
}
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject}};

test('manual review loads all same-issue daily pools without replacing the reviewed source or selections',async()=>{
 const s=page();s.data=manual();const original=s.data,calls=[];
 s.addPools([s.poolChoices[0]]);const selected=JSON.stringify(s.selectedPools),saved=JSON.stringify(s.savedPools);
 s.read=async url=>{calls.push(url);return daily()};await s.loadDailyPoolCatalog();
 assert.deepEqual(calls,['/api/recommendations/issues/2026288?archive=daily']);assert.equal(s.data,original);
 assert.equal(s.dailyPoolChoices.length,2);assert.equal(s.otherPoolChoices.length,1);assert.equal(s.poolChoices.length,3);
 assert.deepEqual(s.poolChoices.map(p=>p.source.sha256),['daily-2026288','daily-2026288','manual-2026288']);
 assert.equal(JSON.stringify(s.selectedPools),selected);assert.equal(JSON.stringify(s.savedPools),saved);
});

test('daily entry reuses its real snapshot without another request or duplicate pools',async()=>{
 const s=page();s.data=daily();s.read=()=>{throw Error('unnecessary network read')};
 await s.loadDailyPoolCatalog();assert.equal(s.poolChoices.length,2);assert.equal(s.otherPoolChoices.length,0);
 s.data={...manual(),archive_id:'saved:original'};await s.loadDailyPoolCatalog();
 assert.equal(s.poolChoices.length,3);assert.equal(s.dailyPoolChoices.length,2);
});

test('late daily response from a previous issue cannot contaminate the new issue',async()=>{
 const s=page(),wait=deferred();s.data=manual();s.read=()=>wait.promise;
 const old=s.loadDailyPoolCatalog();assert.equal(s.poolDailyBusy,true);
 s.data=daily('2026289');await s.loadDailyPoolCatalog();wait.resolve(daily());await old;
 assert.equal(s.dailyPoolSnapshot.issue,'2026289');assert.equal(s.poolDailyBusy,false);
 assert.ok(s.poolChoices.every(p=>p.source.issue==='2026289'));
});

test('missing daily archive is explicit and does not reuse another issue or invent pools',async()=>{
 const s=page();s.data=daily();await s.loadDailyPoolCatalog();
 s.data=manual('2020001',false);s.read=()=>{throw Error('no daily source exists')};await s.loadDailyPoolCatalog();
 assert.equal(s.poolDailyMissing,true);assert.equal(s.dailyPoolChoices.length,0);assert.equal(s.poolChoices.length,1);
 assert.equal(s.dailyPoolSnapshot,null);assert.equal(s.poolDailyError,'');
});

test('failed automatic-pool read remains visible and retry restores the complete catalog',async()=>{
 const s=page();s.data=manual();s.read=async()=>{throw Error('service busy')};await s.loadDailyPoolCatalog();
 assert.match(s.poolDailyError,/service busy/);assert.equal(s.poolDailyMissing,false);assert.equal(s.poolDailyBusy,false);
 assert.equal(s.poolChoices.length,1);s.read=async()=>daily();await s.loadDailyPoolCatalog();
 assert.equal(s.poolDailyError,'');assert.equal(s.poolChoices.length,3);assert.equal(s.data.archive_id,'interactive:actual');
});

test('a wrong issue or wrong source response is rejected instead of merging its numbers',async()=>{
 for(const value of [daily('2026289'),manual(),{...daily(),strategies:null}]){
  const s=page();s.data=manual();s.read=async()=>value;await s.loadDailyPoolCatalog();
  assert.match(s.poolDailyError,/不一致/);assert.equal(s.dailyPoolChoices.length,0);assert.equal(s.poolChoices.length,1);
 }
});

test('search distinguishes all available pools from selected pools and clearing it restores the list',async()=>{
 const s=page();s.data=manual();s.read=async()=>daily();await s.loadDailyPoolCatalog();
 s.addPools([s.otherPoolChoices[0]]);s.poolSearch='compound';
 assert.equal(s.filteredPoolChoices.length,1);assert.equal(s.poolChoices.length,3);assert.equal(s.selectedPools.length,1);
 assert.equal(s.filteredDailyPoolChoices.length,1);assert.equal(s.filteredOtherPoolChoices.length,0);
 s.poolSearch='';assert.equal(s.filteredPoolChoices.length,3);assert.equal(s.selectedPools.length,1);
});

test('two selected automatic pools yield their real intersection and retain frozen provenance',async()=>{
 const s=page();s.data=manual();s.read=async()=>daily();await s.loadDailyPoolCatalog();
 s.addPools(s.dailyPoolChoices);assert.deepEqual(s.poolAnalysis.common_numbers,[2,3]);
 assert.equal(s.poolAnalysis.pool_count,2);assert.equal(s.savedPools.length,2);
 assert.ok(s.selectedPools.every(p=>p.source.archive==='daily'&&p.source.sha256==='daily-2026288'));
 s.clearCurrentPools();assert.equal(s.selectedPools.length,0);assert.equal(s.savedPools.length,2);
});

test('reset after failed navigation invalidates outstanding catalog loads',async()=>{
 const s=page(),wait=deferred();s.data=manual();s.read=()=>wait.promise;
 const loading=s.loadDailyPoolCatalog();s.data={};s.resetDailyPoolCatalog();wait.resolve(daily());await loading;
 assert.equal(s.dailyPoolSnapshot,null);assert.equal(s.poolDailyBusy,false);assert.equal(s.poolChoices.length,0);
});

test('actual review navigation loads manual and automatic pools through the shared reader while keeping its URL',async()=>{
 const requests=[],urls=[],context=vm.createContext({URLSearchParams,Promise,
  location:{search:'',hash:'#pool-intersection'},history:{replaceState:(_a,_b,url)=>urls.push(url)},
  fetch:async url=>{requests.push(url);return {ok:true,json:async()=>url.endsWith('?archive=daily')?daily():manual()}}});
 for(const file of ['review_common.js','review_controls.js'])vm.runInContext(fs.readFileSync(require.resolve('../src/web/static/'+file),'utf8'),context);
 const s=page();Object.assign(s,context.ReviewControlsMixin.data(),{issue:'2026288',archive:'interactive:actual',seq:0,busy:false});
 for(const [name,fn] of Object.entries(context.ReviewControlsMixin.methods))s[name]=fn.bind(s);
 s.read=context.ReviewCommonMixin.methods.read.bind(s);await s.loadReviewIssue(true);
 assert.deepEqual(requests,['/api/recommendations/issues/2026288?archive=interactive%3Aactual','/api/recommendations/issues/2026288?archive=daily']);
 assert.equal(s.poolChoices.length,3);assert.equal(s.archive,'interactive:actual');assert.equal(s.busy,false);
 assert.match(urls[0],/archive=interactive%3Aactual/);
});
