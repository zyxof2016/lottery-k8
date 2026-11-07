const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
function state(){
 const context=vm.createContext({window:{}});
 vm.runInContext(fs.readFileSync('src/web/static/live_review.js','utf8'),context);
 const mixin=context.window.LiveReviewMixin,s={...mixin.data(),liveReport:{existing:true}};
 for(const [key,fn] of Object.entries(mixin.methods))s[key]=fn.bind(s);
 Object.defineProperty(s,'pool11TrialPeriod',{get:()=>mixin.computed.pool11TrialPeriod.call(s)});
 return s;
}
test('11-number trial uses the shared reader and selects a real period without changing the main review',async()=>{
 const s=state(),calls=[];s.issue='2026291';s.read=async url=>{calls.push(url);return {periods:[{issue:'2026292'}]}};
 await s.loadPool11Trial();assert.deepEqual(calls,['/api/recommendations/pool11-trial?limit=30']);
 assert.equal(s.pool11TrialIssue,'2026292');assert.equal(s.pool11TrialPeriod.issue,'2026292');assert.equal(s.issue,'2026291');
 assert.equal(s.liveReport.existing,true);assert.equal(s.pool11TrialBusy,false);
});
test('trial refresh keeps an existing period choice and handles an empty report',async()=>{
 const s=state();s.pool11TrialIssue='2026291';s.read=async()=>({periods:[{issue:'2026292'},{issue:'2026291'}]});
 await s.loadPool11Trial();assert.equal(s.pool11TrialPeriod.issue,'2026291');
 s.read=async()=>({available:false,periods:[]});await s.loadPool11Trial();assert.equal(s.pool11TrialIssue,'');assert.equal(s.pool11TrialPeriod,null);
});
test('trial API failure is visible and clears only its own stale report; retry recovers',async()=>{
 const s=state();s.pool11TrialReport={periods:[{issue:'old'}]};s.read=async()=>{throw Error('签署校验失败')};
 await s.loadPool11Trial();assert.match(s.pool11TrialError,/签署/);assert.equal(s.pool11TrialReport,null);assert.equal(s.liveReport.existing,true);
 s.read=async()=>({periods:[{issue:'new'}]});await s.loadPool11Trial();assert.equal(s.pool11TrialError,'');assert.equal(s.pool11TrialPeriod.issue,'new');
});
