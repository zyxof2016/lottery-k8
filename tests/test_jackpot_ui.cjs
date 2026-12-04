const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
test('every generator preset requests only single, compound or dantuo plans',async()=>{
 let options;const calls=[];
 const context=vm.createContext({console,setTimeout:()=>{},navigator:{},
  authFetch:async(url,request)=>{calls.push(JSON.parse(request.body));return {json:async()=>({success:true,plan:{issue:'2026292'}})}},
  Vue:{createApp:value=>{options=value;return {mount:()=>{}}},ref:value=>({value}),reactive:value=>value,
   computed:get=>({get value(){return get()}}),onMounted:()=>{}}});
 const html=fs.readFileSync('src/web/static/index.html','utf8');
 vm.runInContext(html.match(/<script>\s*(const \{ createApp[\s\S]*?)<\/script>/)[1],context);
 const state=options.setup();state.genForm.issue='2026292';
 const presets=[...html.matchAll(/applyPreset\('([a-z0-9_]+)'\)/g)].map(m=>m[1]);
 assert.deepEqual(presets,['small_prize_3','single_5','pick9_comp10','pick9_comp11','pick10_comp11']);
 for(const preset of presets){state.applyPreset(preset);await new Promise(setImmediate);}
 assert.deepEqual(calls.map(c=>[c.pick_n,c.mode]),[[4,'single_multi'],[10,'single_multi'],[9,'compound'],[9,'compound'],[10,'compound']]);
 assert.ok(calls.every(c=>!('plan_type' in c)));
});
function state(){
 const context=vm.createContext({window:{},navigator:{clipboard:{writeText:async()=>{}}}});
 vm.runInContext(fs.readFileSync('src/web/static/live_review.js','utf8'),context);
 const mixin=context.window.LiveReviewMixin,s={...mixin.data(),liveReport:{original:true},pool11TrialReport:{original:true},nums:ns=>ns.join(' ')};
 for(const [key,fn] of Object.entries(mixin.methods))s[key]=fn.bind(s);
 for(const [key,fn] of Object.entries(mixin.computed))Object.defineProperty(s,key,{get:()=>fn.call(s)});
 return {s,context};
}
test('jackpot loading failure clears only its own report and retry uses the shared reader',async()=>{
 const {s}=state();s.read=async()=>{throw Error('签署失败')};await s.loadJackpotTrial();
 assert.match(s.jackpotTrialError,/签署/);assert.equal(s.liveReport.original,true);assert.equal(s.pool11TrialReport.original,true);
 const calls=[];s.read=async url=>{calls.push(url);return {periods:[{issue:'2026292',rows:[{key:'jackpot_balanced_11'}]}]}};
 await s.loadJackpotTrial();assert.deepEqual(calls,['/api/recommendations/jackpot-trial?limit=30']);
 assert.equal(s.jackpotTrialError,'');assert.equal(s.jackpotSelectedPlan.key,'jackpot_balanced_11');
});
test('review and pending views retain their issue identity across refresh and copy carries the outcome status',async()=>{
 const {s,context}=state();let copied='';context.navigator.clipboard.writeText=async text=>{copied=text};
 const plan={key:'jackpot_balanced_11',label:'头奖目标',tickets:[[1,2,3,4,5,6,7,8,9,10]]};
 const settled={issue:'2026292',status:'settled',eligible:true,source_sha256:'settled-source',rows:[plan]};
 const pending={issue:'2026293',status:'pending',timing_eligible:true,source_sha256:'pending-source',rows:[plan]};
 s.read=async()=>({periods:[pending,settled],ticket_review:{periods:[{issue:settled.issue,rows:[{key:plan.key,tickets:['actual-reviewed-ticket']}]}]}});
 await s.loadJackpotTrial();assert.equal(s.jackpotTrialIssue,'2026293');assert.equal(s.jackpotPendingPeriod.issue,'2026293');
 assert.equal(s.jackpotLatestSettled.issue,'2026292');assert.equal(s.jackpotTicketReview,null);
 await s.copyJackpotTickets();assert.match(copied,/2026293期/);assert.match(copied,/待开奖/);assert.match(copied,/pending-source/);
 s.jackpotTrialIssue='2026292';await s.loadJackpotTrial();assert.equal(s.jackpotTrialIssue,'2026292');
 assert.equal(s.jackpotTicketReview.tickets[0],'actual-reviewed-ticket');
 await s.copyJackpotTickets();assert.match(copied,/已开奖，仅供复盘/);assert.match(copied,/settled-source/);
 pending.timing_eligible=false;s.jackpotTrialIssue='2026293';assert.equal(s.jackpotPendingPeriod,null);
 await s.copyJackpotTickets();assert.match(copied,/事前校验未通过/);
});
test('copying the selected jackpot plan retains all eleven rows and exact source identity',async()=>{
 const {s,context}=state();let copied='';context.navigator.clipboard.writeText=async text=>{copied=text};
 s.jackpotTrialReport={periods:[{issue:'2026292',source_sha256:'actual-archive',rows:[{key:'jackpot_balanced_11',label:'头奖目标',
  tickets:Array.from({length:11},(_,i)=>Array.from({length:10},(_,j)=>i+j+1))}]}]};
 await s.copyJackpotTickets();assert.equal((copied.match(/第\d+注/g)||[]).length,11);
 assert.match(copied,/各1倍|每注1倍/);assert.match(copied,/共22元/);assert.match(copied,/actual-archive/);
 context.navigator.clipboard.writeText=async()=>{throw Error('denied')};await s.copyJackpotTickets();assert.match(s.reviewNotice,/复制失败/);
});
test('deep diagnostics follow the selected issue and plan while aggregate results retain the common window',()=>{
 const {s}=state();
 s.jackpotTrialReport={periods:[{issue:'2026294',rows:[{key:'jackpot_balanced_11'},{key:'full:fusion'}]},
  {issue:'2026293',rows:[{key:'jackpot_balanced_11'},{key:'full:fusion'}]}],deep_review:{
   periods:[{issue:'2026294',rows:[{key:'jackpot_balanced_11',gap:null}]},
    {issue:'2026293',rows:[{key:'jackpot_balanced_11',gap:{pool_shortfall:0,assembly_shortfall:6}},
     {key:'full:fusion',gap:{pool_shortfall:7,assembly_shortfall:0}}]}],
   summaries:[{key:'jackpot_balanced_11',periods:2,net_profit:-41},{key:'full:fusion',periods:2,net_profit:-44}]}};
 assert.equal(s.jackpotDeepPlan.gap,null);assert.equal(s.jackpotDeepSummary.net_profit,-41);
 s.jackpotTrialIssue='2026293';assert.equal(s.jackpotDeepPlan.gap.assembly_shortfall,6);
 s.jackpotPlanKey='full:fusion';assert.equal(s.jackpotDeepPlan.gap.pool_shortfall,7);
 assert.equal(s.jackpotDeepSummary.net_profit,-44);assert.equal(s.jackpotDeepSummary.periods,2);
});
test('hit band and zero-hit prize stay attached to the selected issue and candidate',()=>{
 const {s}=state();
 const html=fs.readFileSync('src/web/static/trials.html','utf8');
 assert.match(html,/本期基础奖金 \/ 净额/);
 assert.match(html,/全部来自选十中0返奖/);
 assert.match(html,/另含选十中0返奖/);
 assert.match(html,/累计投入 \/ 正向命中奖金 \/ 中0返奖/);
 assert.match(html,/id="live-prize-split"/);
 assert.match(html,/零命中返奖是整注未中号码时的规则返还/);
 assert.match(html,/全部是零命中返奖/);
 assert.match(html,/正向回本 \/ 靠中0才回本/);
 s.jackpotTrialIssue='2026296';
 s.jackpotPlanKey='jackpot_balanced_11';
 s.jackpotTrialReport={periods:[{issue:'2026296',rows:[
   {key:'jackpot_balanced_11',max_hits:7},{key:'full:uniform',max_hits:0}]}],
  deep_review:{periods:[{issue:'2026296',rows:[
   {key:'jackpot_balanced_11',max_hits_reference:{central95_max_hits_range:[4,6]}},
   {key:'full:uniform',max_hits_reference:{central95_max_hits_range:[0,4]}}]}]},
  ticket_review:{periods:[{issue:'2026296',rows:[
   {key:'jackpot_balanced_11',prize_split:{known:true,only_zero_hit_prize:false,zero_hit_prize:4,zero_hit_tickets:2,awarded_positive_prize:80,awarded_positive_tickets:1}},
   {key:'full:uniform',prize_split:{known:true,only_zero_hit_prize:true,zero_hit_prize:22,zero_hit_tickets:11,awarded_positive_prize:0,awarded_positive_tickets:0}}]}]}};
 assert.equal(s.jackpotRowBand(s.jackpotTrialPeriod.rows[0]),'高于常见范围');
 assert.equal(s.jackpotRowBand(s.jackpotTrialPeriod.rows[1]),'落在常见范围');
 assert.equal(s.jackpotPrizeSplit('jackpot_balanced_11').zero_hit_prize,4);
 assert.equal(s.jackpotPrizeSplit('full:uniform').only_zero_hit_prize,true);
 s.jackpotTrialIssue='2026302';
 s.jackpotTrialReport.periods.push({issue:'2026302',rows:[{key:'jackpot_balanced_11',max_hits:null}]});
 s.jackpotTrialReport.deep_review.periods.push({issue:'2026302',rows:[{key:'jackpot_balanced_11',max_hits_reference:{central95_max_hits_range:[4,6]}}]});
 assert.equal(s.jackpotRowBand(s.jackpotSelectedPlan),'');
 assert.equal(s.jackpotPrizeSplit('jackpot_balanced_11'),null);
});
test('historical optimization waits for its tab so the single calculation worker stays available for generation',async()=>{
 let options;const calls=[];
 const context=vm.createContext({console,setTimeout:()=>{},navigator:{},
  fetch:async url=>{calls.push(url);return {ok:true,json:async()=>({backtest_results:{ready:true}})}},
  Vue:{createApp:value=>{options=value;return {mount:()=>{}}},ref:value=>({value}),reactive:value=>value,
   computed:get=>({get value(){return get()}}),onMounted:()=>{}}});
 const html=fs.readFileSync('src/web/static/index.html','utf8');
 vm.runInContext(html.match(/<script>\s*(const \{ createApp[\s\S]*?)<\/script>/)[1],context);
 const s=options.setup();assert.deepEqual(calls,[]);
 s.selectTab('backtest');await new Promise(setImmediate);s.selectTab('backtest');await new Promise(setImmediate);
 assert.deepEqual(calls,['/api/backtest/optimization']);assert.equal(s.optimizationLoading.value,false);
});
