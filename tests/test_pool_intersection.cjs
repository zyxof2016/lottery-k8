const {test} = require('node:test');
const assert = require('node:assert/strict');
const {parse, normalize, analyze, csv} = require('../src/web/static/pool_intersection.js');
const pool = (id, numbers, label = id) => ({id, label, numbers});
const fixture = () => [pool('a', [1, 1, 2, 3]), pool('b', [2, 3, 4]), pool('c', [3, 4, 5])];

test('parses common Chinese separators and full-width digits, then removes duplicates', () => {
  assert.deepEqual(parse('０１，02、3; 80；01\n03\t05'), [1, 2, 3, 5, 80]);
});

test('invalid input is rejected without silently accepting a partial pool', () => {
  for (const text of ['', ' ', '01 0', '1 81', '-1 2', '1.5', '1e1', '1x', '1|2', '1-10']) {
    assert.throws(() => parse(text), Error, text);
  }
});

test('strict intersection and pool frequency are independent of ticket repetitions', () => {
  const r = analyze(fixture());
  assert.deepEqual(r.common_numbers, [3]);
  assert.deepEqual(r.union_numbers, [1, 2, 3, 4, 5]);
  assert.deepEqual(r.ranked_numbers.map(n => [n.number, n.pool_count]), [[3, 3], [2, 2], [4, 2], [1, 1], [5, 1]]);
  assert.deepEqual(r.high_frequency_numbers.map(n => n.number), [3, 2, 4]);
  assert.deepEqual(r.ranked_numbers[1].present_pool_ids, ['a', 'b']);
  assert.deepEqual(r.ranked_numbers[1].missing_pool_ids, ['c']);
});

test('changing the selected subset recomputes the intersection denominator', () => {
  const [a, b, c] = fixture();
  assert.deepEqual(analyze([a, b]).common_numbers, [2, 3]);
  assert.deepEqual(analyze([b, c]).common_numbers, [3, 4]);
  assert.equal(analyze([b, c]).ranked_numbers[0].pool_fraction, 1);
});

test('no selection produces no invented common numbers', () => {
  const r = analyze([]);
  assert.equal(r.pool_count, 0);
  assert.deepEqual(r.common_numbers, []);
  assert.deepEqual(r.ranked_numbers, []);
  assert.deepEqual(r.high_frequency_numbers, []);
});

test('a single pool is its own intersection and has a valid one-pool threshold', () => {
  const r = analyze([pool('a', [80, 1, 1])]);
  assert.deepEqual(r.common_numbers, [1, 80]);
  assert.equal(r.minimum_pool_count, 1);
  assert.ok(r.ranked_numbers.every(n => n.pool_count === 1 && n.pool_fraction === 1));
});

test('disjoint pools have no common numbers and no frequency-two numbers', () => {
  const r = analyze([pool('a', [1, 2]), pool('b', [3, 4])]);
  assert.deepEqual(r.common_numbers, []);
  assert.deepEqual(r.high_frequency_numbers, []);
  assert.equal(r.union_numbers.length, 4);
});

test('an explicitly empty pool empties the strict intersection', () => {
  const r = analyze([pool('a', [1, 2]), pool('empty', [])]);
  assert.deepEqual(r.common_numbers, []);
  assert.deepEqual(r.ranked_numbers[0].missing_pool_ids, ['empty']);
});

test('repeating the same source identity is rejected to prevent inflated frequency', () => {
  assert.throws(() => analyze([pool('a', [1]), pool('a', [2])]), /唯一标识/);
});

test('identical content from different pools is counted and disclosed', () => {
  const r = analyze([pool('a', [1, 2]), pool('b', [2, 1, 1]), pool('c', [1, 3])]);
  assert.equal(r.distinct_number_sets, 2);
  assert.deepEqual(r.identical_pool_groups, [['a', 'b']]);
  assert.deepEqual(r.common_numbers, [1]);
  assert.equal(r.ranked_numbers[0].pool_count, 3);
});

test('threshold only filters displayed rows; complete union and export stay intact', () => {
  const r = analyze(fixture(), 3);
  assert.deepEqual(r.high_frequency_numbers.map(n => n.number), [3]);
  assert.equal(r.ranked_numbers.length, 5);
  assert.equal(csv(r).split('\r\n').length, 6);
  assert.equal(analyze(fixture(), 99).minimum_pool_count, 3);
  for (const minimum of [0, -1, 1.5, '2', NaN]) assert.throws(() => analyze(fixture(), minimum));
});

test('source numbers and archive provenance are copied without mutating input', () => {
  const input = fixture();
  input[0].source = {issue: '2026275', archive: 'daily', strategy: 'fusion_adaptive',
    sha256: 'f'.repeat(64), kind: 'daily', secret: 'ignored'};
  const before = JSON.stringify(input), r = analyze(input);
  assert.equal(JSON.stringify(input), before);
  assert.equal(r.pools[0].source.sha256, 'f'.repeat(64));
  assert.equal(r.pools[0].source.secret, undefined);
  r.pools[0].numbers.push(79);
  assert.equal(JSON.stringify(input), before);
});

test('strict validation rejects malformed pool lists and non-integer numbers', () => {
  for (const input of [null, {}, [pool('', [1])], [pool('a', [true])], [pool('a', ['1'])],
    [pool('a', [1.1])], [pool('a', [81])], [pool('a', [0])], [pool('a', [1], '')]]) {
    assert.throws(() => normalize(input));
  }
});

test('CSV has complete frequency-ordered rows and neutralizes spreadsheet formulas in custom labels', () => {
  const r = analyze([pool('a', [1, 2], '=1+1'), pool('b', [2, 3], '名字"含逗号,')]);
  const text = csv(r), rows = text.split('\r\n');
  assert.equal(rows.length, 4);
  assert.ok(rows[1].startsWith('"02","2","2","1","是"'));
  assert.ok(text.includes('"\'=1+1'));
  assert.ok(text.includes('名字""含逗号,'));
});

const settledDraw = () => ({issue: '2026274', date: '2026-10-15', numbers: [...Array.from({length: 18}, (_, i) => i + 1), 79, 80]});
const mixedFixture = () => [pool('a', [1, 3, 21, 80]), pool('b', [3, 21, 79]), pool('c', [3, 21, 78])];

test('settled draw marks every union number and counts common, high-frequency and union hits', () => {
  const r = analyze(mixedFixture(), 2, settledDraw());
  assert.equal(r.draw_comparison.status, 'settled');
  assert.deepEqual(r.common_numbers, [3, 21]);
  assert.deepEqual(r.common_review.hit_numbers, [3]);
  assert.deepEqual(r.common_review.non_hit_numbers, [21]);
  assert.equal(r.common_review.hit_count, 1);
  assert.equal(r.high_frequency_review.hit_count, 1);
  assert.deepEqual(r.union_review.hit_numbers, [1, 3, 79, 80]);
  assert.equal(r.ranked_numbers.find(row => row.number === 21).draw_hit, false);
  assert.equal(r.ranked_numbers.find(row => row.number === 80).draw_hit, true);
});

test('pending or absent draw keeps all hit fields unknown rather than reporting zero misses', () => {
  for (const draw of [null, {issue: '2026275', numbers: null}]) {
    const r = analyze(mixedFixture(), 2, draw);
    assert.ok(r.ranked_numbers.every(row => row.draw_hit === null));
    for (const review of [r.common_review, r.high_frequency_review, r.union_review]) {
      assert.equal(review.hit_count, null);
      assert.equal(review.hit_numbers, null);
      assert.equal(review.non_hit_numbers, null);
    }
  }
});

test('draw changes never alter intersection membership or frequency order', () => {
  const pools = mixedFixture(), before = JSON.stringify(pools);
  const a = analyze(pools, 2, settledDraw());
  const b = analyze(pools, 2, {issue: '2026273', numbers: Array.from({length: 20}, (_, i) => i + 21)});
  assert.deepEqual(a.common_numbers, b.common_numbers);
  assert.deepEqual(a.ranked_numbers.map(row => [row.number, row.pool_count]), b.ranked_numbers.map(row => [row.number, row.pool_count]));
  assert.deepEqual(a.high_frequency_review.hit_numbers, [3]);
  assert.deepEqual(b.high_frequency_review.hit_numbers, [21]);
  assert.equal(JSON.stringify(pools), before);
});

test('mixed-issue pools are compared to one explicit target draw and never stitched together', () => {
  const pools = mixedFixture();
  pools[0].source = {issue: '2026273', kind: 'daily'};
  pools[1].source = {issue: '2026274', kind: 'daily'};
  const r = analyze(pools, 2, settledDraw());
  assert.equal(r.draw_comparison.issue, '2026274');
  assert.equal(r.draw_comparison.cross_issue, true);
  assert.equal(r.draw_comparison.other_issue_pool_count, 1);
  assert.deepEqual(r.draw_comparison.source_issues, ['2026273', '2026274']);
  assert.deepEqual(r.common_review.hit_numbers, [3]);
});

test('draw validation rejects missing target issue, incomplete draws and repeated winners', () => {
  for (const draw of [{numbers: settledDraw().numbers}, {issue: 'x', numbers: null},
    {issue: '2026274', numbers: [1]}, {issue: '2026274', numbers: Array(20).fill(1)},
    {issue: '2026274', numbers: [...settledDraw().numbers, 21]},
    {issue: '2026274', numbers: [...settledDraw().numbers.slice(0, 19), 81]}]) {
    assert.throws(() => analyze(mixedFixture(), 2, draw));
  }
});

test('export preserves full draw context and per-number hit status beyond the display threshold', () => {
  const r = analyze(mixedFixture(), 3, settledDraw());
  const json = JSON.parse(JSON.stringify(r)), text = csv(r);
  assert.equal(json.schema_version, 2);
  assert.equal(json.draw_comparison.issue, '2026274');
  assert.equal(json.draw_comparison.numbers.length, 20);
  assert.equal(json.ranked_numbers.length, 6);
  assert.ok(text.includes('"开奖对照期号","是否开出"'));
  assert.ok(text.split('\r\n').find(row => row.startsWith('"80"')).endsWith('"2026274","是"'));
  assert.ok(text.split('\r\n').find(row => row.startsWith('"21"')).endsWith('"2026274","否"'));
});
