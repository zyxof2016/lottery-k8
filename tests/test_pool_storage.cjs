const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');
const source = fs.readFileSync(require.resolve('../src/web/static/pool_intersection.js'), 'utf8');
const key = 'lottery.pool-intersection.v2', legacyKey = 'lottery.pool-intersection.v1';
const pool = (id, numbers = [1, 3, 80]) => ({id, label: id, numbers, source: {kind: 'custom'}});
function storage(initial = {}) {
  const entries = new Map(Object.entries(initial));
  return {getItem: k => entries.get(k) ?? null, setItem: (k, v) => entries.set(k, String(v)), removeItem: k => entries.delete(k)};
}
function page(local = storage(), session = storage(), mount = true) {
  const context = {module: {exports: {}}, localStorage: local, sessionStorage: session, crypto: webcrypto};
  vm.runInNewContext(source, context);
  const mixin = context.module.exports.vueMixin();
  const state = {...mixin.data(), data: {}, sourceName: kind => kind, strategyName: name => name};
  for (const [k, fn] of Object.entries(mixin.methods)) state[k] = fn.bind(state);
  for (const [k, fn] of Object.entries(mixin.computed)) {
    Object.defineProperty(state, k, {get: (typeof fn === 'function' ? fn : fn.get).bind(state)});
  }
  if (mount) mixin.mounted.call(state);
  return state;
}
const snapshot = state => JSON.parse(JSON.stringify(state));

test('manual additions survive clearing selections, reload and closing the tab', () => {
  const local = storage(), s = page(local);
  s.poolCustomName = '收到的号码池'; s.poolCustomText = '80 03 01 03'; s.addCustomPool(); s.persistPools();
  const id = s.selectedPools[0].id;
  assert.deepEqual(snapshot(s.savedPools[0].numbers), [1, 3, 80]);
  s.clearPools(); s.persistPools();
  assert.equal(s.selectedPools.length, 0);
  assert.equal(s.savedPools.length, 1);
  const reopened = page(local, storage());
  assert.equal(reopened.selectedPools.length, 0);
  assert.equal(reopened.savedPools[0].id, id);
  reopened.togglePool(reopened.savedPools[0]); reopened.persistPools();
  assert.equal(reopened.poolAnalysis.pool_count, 1);
  assert.deepEqual(snapshot(reopened.poolAnalysis.common_numbers), [1, 3, 80]);
  assert.equal(page(local, storage()).selectedPools[0].id, id);
});

test('deselecting one pool or the current archive never removes saved snapshots', () => {
  const local = storage(), s = page(local);
  s.data = {issue: '2026280', archive_id: 'daily', strategies: [{name: 'fusion', unique_numbers: [1, 2, 3]}]};
  s.selectAllPools(); s.addPools([pool('manual'), pool('other-archive')]);
  s.clearCurrentPools(); s.persistPools();
  assert.deepEqual(snapshot(s.selectedPools.map(p => p.id)), ['manual', 'other-archive']);
  assert.equal(s.savedPools.length, 3);
  s.removePool('manual'); s.persistPools();
  const restored = page(local);
  assert.equal(restored.savedPools.length, 3);
  assert.deepEqual(snapshot(restored.selectedPools.map(p => p.id)), ['other-archive']);
  assert.equal(restored.savedPools[0].source.issue, '2026280');
});

test('the archive and saved-list controls share an identity without double counting', () => {
  const s = page();
  s.addPools([pool('same')]); s.addPools([pool('same')]);
  assert.equal(s.savedPools.length, 1);
  assert.equal(s.poolAnalysis.pool_count, 1);
  s.togglePool(s.savedPools[0]);
  assert.equal(s.poolAnalysis.pool_count, 0);
  assert.equal(s.savedPools.length, 1);
  s.togglePool(s.savedPools[0]);
  assert.equal(s.poolAnalysis.ranked_numbers[0].pool_count, 1);
});

test('existing session selections migrate once and keep their numbers, provenance and threshold', () => {
  const archived = {...pool('old'), source: {kind: 'daily', issue: '2026279', archive: 'daily', sha256: 'abc'}};
  const local = storage(), session = storage({[legacyKey]: JSON.stringify({pools: [archived], minimum: 3})});
  const s = page(local, session);
  assert.equal(s.poolMinCount, 3);
  assert.deepEqual(snapshot(s.savedPools), [archived]);
  assert.equal(session.getItem(legacyKey), null);
  s.clearPools(); s.persistPools();
  assert.equal(page(local, session).selectedPools.length, 0);
  assert.equal(page(local).savedPools[0].source.sha256, 'abc');
});

test('migration from another old tab adds its pool without undoing a deliberate empty selection', () => {
  const local = storage(), first = page(local);
  first.addPools([pool('existing')]); first.clearPools(); first.persistPools();
  const session = storage({[legacyKey]: JSON.stringify({pools: [pool('another-old-tab')], minimum: 2})});
  const s = page(local, session);
  assert.equal(s.savedPools.length, 2);
  assert.equal(s.selectedPools.length, 0);
  assert.equal(session.getItem(legacyKey), null);
});

test('a stale open tab cannot erase pools saved by another tab', () => {
  const local = storage(), a = page(local), b = page(local);
  a.addPools([pool('from-a')]); a.persistPools();
  b.addPools([pool('from-b')]); b.clearPools(); b.persistPools();
  assert.deepEqual(JSON.parse(local.getItem(key)).pools.map(p => p.id), ['from-a', 'from-b']);
  a.clearPools(); a.persistPools();
  const reopened = page(local);
  assert.equal(reopened.savedPools.length, 2);
  assert.equal(reopened.selectedPools.length, 0);
});

test('unreadable or newer saved data stays untouched instead of being replaced by an empty library', () => {
  for (const raw of ['{broken', '{"version":3}', JSON.stringify({version: 2, pools: [pool('x')], selected_ids: ['missing'], minimum: 2})]) {
    const local = storage({[key]: raw}), s = page(local);
    s.addPools([pool('new')]); s.clearPools(); s.persistPools();
    assert.equal(local.getItem(key), raw);
    assert.equal(s.savedPools.length, 1);
    assert.ok(s.poolStorageNotice.includes('原存储已保留'));
  }
});

test('a failed durable write retains both legacy data and the in-memory library for retry', () => {
  const raw = JSON.stringify({pools: [pool('legacy')], minimum: 2});
  const local = storage(), session = storage({[legacyKey]: raw}), write = local.setItem;
  local.setItem = () => { throw new Error('quota exceeded'); };
  const s = page(local, session);
  assert.equal(s.savedPools.length, 1);
  assert.equal(session.getItem(legacyKey), raw);
  assert.equal(local.getItem(key), null);
  assert.ok(s.poolStorageNotice.includes('存储不可用'));
  local.setItem = write; s.persistPools();
  assert.equal(s.poolStorageNotice, '');
  assert.equal(session.getItem(legacyKey), null);
  assert.equal(page(local).savedPools.length, 1);
});

test('malformed old selections are retained and do not poison a valid durable library', () => {
  const local = storage(), s = page(local);
  s.addPools([pool('valid')]); s.persistPools();
  const session = storage({[legacyKey]: JSON.stringify({pools: [pool('bad')]})});
  const restored = page(local, session);
  assert.equal(restored.savedPools.length, 1);
  assert.ok(restored.poolStorageNotice.includes('旧标签页'));
  assert.notEqual(session.getItem(legacyKey), null);
  assert.equal(JSON.parse(local.getItem(key)).minimum, 2);
});

test('watchers cannot write an empty library before restoration', () => {
  const raw = JSON.stringify({version: 2, pools: [pool('saved')], selected_ids: ['saved'], minimum: 2});
  const local = storage({[key]: raw}), s = page(local, storage(), false);
  s.persistPools();
  assert.equal(local.getItem(key), raw);
});
