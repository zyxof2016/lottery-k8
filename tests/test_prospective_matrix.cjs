const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function setup(pending = false) {
  const context = {window: {},Blob};
  vm.runInNewContext(fs.readFileSync(require.resolve('../src/web/static/prospective_review.js'), 'utf8'), context);
  const mixin = context.window.ProspectiveReviewMixin;
  const rows = [
    ['model:20', 'baseline', [1,2,3]], ['uniform:20', 'baseline', [1,2,3]],
    ['number:a:20', 'number_model', [2,3,4]], ['number:b:20', 'number_model', [3,4,5]],
    ['number:c:20', 'number_model', [3,5,6]], ['allocation:a', 'allocation', [1,2,3]],
  ].map(([key,family,numbers]) => ({key, family, size:20, label:key, timing_eligible:true, eligible:!pending,
    summary:{unique_numbers:numbers},ranked_numbers:Array.from({length:80},(_,i)=>({number:i+1,rank:i+1,selected:numbers.includes(i+1),exposure:numbers.includes(i+1)?1:0}))}));
  const state = {...mixin.data(), prospectiveIssue:'2026281', prospectiveReport:{periods:[{issue:'2026281',draw_numbers:pending?null:Array.from({length:20},(_,i)=>i+1),rows}]}};
  for (const [key,fn] of Object.entries(mixin.methods)) state[key]=fn.bind(state);
  for (const [key,fn] of Object.entries(mixin.computed)) Object.defineProperty(state,key,{get:()=>fn.call(state)});
  return {state,rows};
}

test('winning matrix has20 draw rows and separates allocation replicas from number models',()=>{
  const {state}=setup();assert.equal(state.prospectiveWinningMatrix.length,20);
  assert.equal(state.prospectiveMatrixModels.length,5);
  assert.equal(state.prospectiveWinningMatrix[0].cells[0].selected,true);
  assert.equal(state.prospectiveWinningMatrix[3].cells[0].selected,false);
});

test('consensus excludes uniform and duplicate allocation votes and accounts for lost fusion hits',()=>{
  const {state}=setup();const all=state.prospectiveConsensus.at(-1);
  assert.deepEqual(Array.from(all.numbers),[3]);assert.deepEqual(Array.from(all.lostFusionHits),[1,2]);
  assert.equal(all.hits.length,1);assert.equal(state.prospectiveConsensus[0].numbers.length,6);
});

test('pending and excluded rows cannot manufacture a score or a complete four-model consensus',()=>{
  const {state,rows}=setup(true);assert.equal(state.prospectiveWinningMatrix.length,0);
  assert.ok(state.prospectiveConsensus.every(r=>r.hits===null&&r.lostFusionHits===null&&r.precision===null));
  rows.find(r=>r.key==='number:a:20').timing_eligible=false;assert.equal(state.prospectiveConsensus.length,0);
});

test('excluding a proven flat source is explicit and leaves original four-pool analysis unchanged',()=>{
  const {state,rows}=setup();const flat=rows.find(r=>r.key==='number:c:20');
  rows.find(r=>r.key==='number:b:20').summary.unique_numbers=[2,3,5];
  flat.score_evidence={available:true,flat:true};
  assert.equal(state.prospectiveFlatSources.length,1);assert.equal(state.prospectiveConsensusSources.length,4);
  assert.equal(state.prospectiveConsensus.length,4);
  state.prospectiveConsensusMode='exclude_flat';assert.equal(state.prospectiveConsensusSources.length,3);
  assert.equal(state.prospectiveConsensus.at(-1).poolCount,3);
  assert.deepEqual(Array.from(state.prospectiveConsensus.at(-1).numbers),[2,3]);
  assert.deepEqual(flat.summary.unique_numbers,[3,5,6]);
  state.prospectiveConsensusMode='all';assert.deepEqual(Array.from(state.prospectiveConsensus.at(-1).numbers),[3]);
});

test('missing scores are not silently classified as flat and do not erase legacy sources',()=>{
  const {state,rows}=setup();rows.find(r=>r.key==='number:c:20').score_evidence={available:false};
  state.prospectiveConsensusMode='exclude_flat';assert.equal(state.prospectiveConsensusSources.length,4);
  assert.equal(state.prospectiveFlatSources.length,0);
});

test('same-budget replacements and overlap follow the selected period and size without overwriting pools',()=>{
  const {state,rows}=setup();const before=JSON.stringify(rows);
  state.prospectivePeriod.replacements=[{key:'a',size:20,hit_delta:2},{key:'b',size:40,hit_delta:-1}];
  state.prospectivePeriod.source_overlap=[{size:20,common_count:10},{size:40,common_count:18}];
  state.prospectiveReport.replacement_summaries=[{key:'a',size:20,periods:6},{key:'b',size:40,periods:6}];
  assert.equal(state.prospectiveReplacements.length,1);assert.equal(state.prospectiveReplacements[0].hit_delta,2);
  assert.equal(state.prospectiveOverlap[0].common_count,10);assert.equal(state.prospectiveReplacementSummaries[0].periods,6);
  state.prospectiveSize=40;assert.equal(state.prospectiveReplacements[0].hit_delta,-1);
  assert.equal(state.prospectiveOverlap[0].common_count,18);assert.equal(JSON.stringify(rows),before);
  state.prospectiveIssue='missing';assert.equal(state.prospectiveReplacements.length,0);
});

test('older reports without replacement diagnostics remain readable',()=>{
  const {state}=setup(true);assert.equal(state.prospectiveReplacements.length,0);
  assert.equal(state.prospectiveReplacementSummaries.length,0);assert.equal(state.prospectiveOverlap.length,0);
});
test('calibration follows the chosen issue while its common window is independent of the number-size selector',()=>{
  const {state}=setup();const original=JSON.stringify(state.prospectiveReport.periods);
  state.prospectiveReport.calibration={common_periods:15,periods:[
    {issue:'2026281',included:true,models:{a:{brier:.1875}}},
    {issue:'2026282',included:false,models:{a:{brier:null}}}]};
  assert.equal(state.prospectiveCalibration.common_periods,15);
  assert.equal(state.prospectiveCalibrationPeriod.models.a.brier,.1875);
  state.prospectiveSize=40;assert.equal(state.prospectiveCalibration.common_periods,15);
  state.prospectiveIssue='2026282';assert.equal(state.prospectiveCalibrationPeriod.models.a.brier,null);
  assert.equal(JSON.stringify(state.prospectiveReport.periods),original);
  state.prospectiveIssue='absent';assert.equal(state.prospectiveCalibrationPeriod,null);
});
test('older reports without calibration keep their original pools available',()=>{
  const {state}=setup();assert.equal(state.prospectiveCalibration,null);
  assert.equal(state.prospectiveCalibrationPeriod,null);assert.equal(state.prospectiveRows.length,6);
});
function deferred(){let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject}}
test('default research window requests120 publications and preserves selected issue, size and pools',async()=>{
  const {state}=setup(),calls=[];state.prospectiveSize=40;state.savedPools=[{id:'original-pool'}];
  state.read=async url=>{calls.push(url);return {periods:[{issue:'2026281',status:'settled'}],review_window:{requested_limit:120}}};
  await state.loadProspectiveReview();assert.deepEqual(calls,['/api/recommendations/prospective-review?limit=120&compact=true&detail_issue=2026281']);
  assert.equal(state.prospectiveIssue,'2026281');assert.equal(state.prospectiveSize,40);
  assert.equal(state.savedPools[0].id,'original-pool');assert.equal(state.prospectiveWindowScope.requested_limit,120);
});
test('stale window success cannot clear busy state or overwrite the latest result',async()=>{
  const {state}=setup(),old=deferred(),latest=deferred();let n=0;state.read=()=>++n===1?old.promise:latest.promise;
  state.prospectiveLimit=30;const first=state.loadProspectiveReview();
  state.prospectiveLimit=60;const second=state.loadProspectiveReview();
  old.resolve({periods:[{issue:'old',status:'settled'}]});await first;
  assert.equal(state.prospectiveBusy,true);assert.equal(state.prospectiveIssue,'2026281');
  latest.resolve({periods:[{issue:'2026282',status:'settled'}],review_window:{requested_limit:60}});await second;
  assert.equal(state.prospectiveIssue,'2026282');assert.equal(state.prospectiveWindowScope.requested_limit,60);
  assert.equal(state.prospectiveBusy,false);
});
test('stale failure cannot erase a newer window and export uses the returned scope',async()=>{
  const {state}=setup(),old=deferred(),latest=deferred();let n=0;state.read=()=>++n===1?old.promise:latest.promise;
  const first=state.loadProspectiveReview();state.prospectiveLimit=60;const second=state.loadProspectiveReview();
  latest.resolve({periods:[{issue:'2026281',status:'settled',rows:[]}],review_window:{requested_limit:60}});await second;
  old.reject(Error('old request failed'));await first;
  assert.equal(state.prospectiveError,'');assert.equal(state.prospectiveWindowScope.requested_limit,60);
  state.prospectiveLimit=120;let filename;state.save=(blob,name)=>{filename=name};await state.downloadProspectiveReview();
  assert.equal(filename,'prospective-trials-2026281-window60.json');
});

test('compact delivery follows the server selection and lazily loads old period details',async()=>{
  const {state}=setup(),urls=[];state.savedPools=[{id:'keep'}];
  state.read=async url=>{urls.push(url);return {periods:[{issue:'2026280',rows:[]}],delivery:{mode:'selected_period',selected_issue:'2026280'}}};
  await state.loadProspectiveReview();assert.equal(state.prospectiveIssue,'2026280');
  await state.loadProspectiveReview();assert.match(urls[1],/detail_issue=2026280$/);
  assert.equal(state.savedPools[0].id,'keep');assert.equal(state.prospectiveBusy,false);
});
test('compact export fetches all details at the returned window and verifies the source identity',async()=>{
  const {state}=setup();const full={content_sha256:'source',calibration:{content_sha256:'scores'},
    review_window:{requested_limit:60,content_sha256:'window'},periods:[{issue:'2026281',rows:[]},{issue:'2026280',rows:[]}]};
  state.prospectiveReport={...full,periods:[{issue:'2026281',rows:[]},{issue:'2026280',rows:null}],delivery:{mode:'selected_period'}};
  state.prospectiveLimit=120;const urls=[];let exported;state.read=async url=>{urls.push(url);return full};
  state.save=(blob,name)=>{exported={blob,name}};await state.downloadProspectiveReview();
  assert.deepEqual(urls,['/api/recommendations/prospective-review?limit=60']);
  assert.equal(exported.name,'prospective-trials-2026281-window60.json');
  assert.deepEqual(JSON.parse(await exported.blob.text()),full);assert.equal(state.prospectiveExportBusy,false);
});
test('failed or changed full exports preserve the displayed report and saved pools',async()=>{
  for(const response of [Error('network failed'),{content_sha256:'changed',periods:[]},
    {content_sha256:'same',periods:[{rows:null}]}]){
    const {state}=setup();const snapshot=state.prospectiveReport={content_sha256:'same',periods:[],delivery:{mode:'selected_period'}};
    state.savedPools=[{id:'keep'}];state.read=async()=>{if(response instanceof Error)throw response;return response};
    state.save=()=>assert.fail('must not export a partial or different report');await state.downloadProspectiveReview();
    assert.ok(state.prospectiveExportError);assert.equal(state.prospectiveError,'');assert.equal(state.prospectiveReport,snapshot);
    assert.equal(state.savedPools[0].id,'keep');assert.equal(state.prospectiveExportBusy,false);
  }
});
test('an in-flight export is deduplicated and cannot save after the display is refreshed',async()=>{
  const {state}=setup(),pending=deferred();const full={content_sha256:'same',periods:[]};
  state.prospectiveReport={...full,delivery:{mode:'selected_period'}};let reads=0;
  state.read=()=>{reads++;return pending.promise};state.save=()=>assert.fail('display changed');
  const first=state.downloadProspectiveReview();await state.downloadProspectiveReview();assert.equal(reads,1);
  state.prospectiveReport={...full};pending.resolve(full);await first;
  assert.ok(state.prospectiveExportError);assert.equal(state.prospectiveExportBusy,false);
});

test('paired coverage follows the selected original issue and size without changing pools',()=>{
  const {state}=setup();const rows=JSON.stringify(state.prospectiveReport.periods);
  state.prospectiveReport.coverage_audit={periods:[{issue:'2026281',rows:[{size:20,hit_delta:2},{size:40,hit_delta:-1}]}],
    summaries:[{size:20,periods:20},{size:40,periods:19}]};
  assert.equal(state.prospectiveCoverageRows[0].hit_delta,2);
  assert.equal(state.prospectiveCoverageSummaries[0].periods,20);
  state.prospectiveSize=40;assert.equal(state.prospectiveCoverageRows[0].hit_delta,-1);
  assert.equal(state.prospectiveCoverageSummaries[0].periods,19);
  state.prospectiveIssue='missing';assert.equal(state.prospectiveCoverageRows.length,0);
  assert.equal(JSON.stringify(state.prospectiveReport.periods),rows);
});
test('older reports keep their original rows without a paired coverage audit',()=>{
  const {state}=setup();assert.equal(state.prospectiveCoverage,null);
  assert.equal(state.prospectiveCoverageRows.length,0);assert.equal(state.prospectiveCoverageSummaries.length,0);
  assert.equal(state.prospectiveRows.length,6);
});
test('full export rejects a different paired audit while preserving the display',async()=>{
  const {state}=setup();const snapshot=state.prospectiveReport={content_sha256:'same',periods:[],
    coverage_audit:{content_sha256:'shown'},delivery:{mode:'selected_period'}};
  state.read=async()=>({content_sha256:'same',periods:[],coverage_audit:{content_sha256:'different'}});
  state.save=()=>assert.fail('changed paired audit');await state.downloadProspectiveReview();
  assert.ok(state.prospectiveExportError);assert.equal(state.prospectiveReport,snapshot);
});
