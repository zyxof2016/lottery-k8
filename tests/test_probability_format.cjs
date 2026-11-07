const test=require('node:test');const assert=require('node:assert/strict');const fs=require('node:fs');const vm=require('node:vm');
const context={window:{}};vm.runInNewContext(fs.readFileSync('src/web/static/review_common.js','utf8'),context);
const format=context.window.ReviewCommonMixin.methods.formatProbability;
test('nonzero small coverage probabilities remain visible',()=>{
 assert.equal(format(.00010313183679527863),'0.0103%');
 assert.equal(format(.00938619142791877),'0.94%');
 assert.equal(format(3.899128770241874e-8),'3.899e-6%');
 for(const p of [Number.MIN_VALUE,1e-12,1e-8,.0001,.01,.5])assert.notEqual(format(p),'0%');
});
test('only certain events display 100 percent',()=>{
 assert.equal(format(0),'0%');assert.equal(format(1),'100%');
 assert.equal(format(1-Number.EPSILON),'>99.99%');
 assert.equal(format(.9867678101084784),'98.68%');
});
test('unknown and invalid probabilities are not labelled zero',()=>{
 for(const p of [null,undefined,NaN,Infinity,-.1,1.1,'0.5',false])assert.equal(format(p),'—');
});
