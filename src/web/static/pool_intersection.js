(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PoolIntersection = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const STORAGE_KEY = 'lottery.pool-intersection.v2';
  const LEGACY_STORAGE_KEY = 'lottery.pool-intersection.v1';

  function numbers(values) {
    if (!Array.isArray(values) || values.some(n => !Number.isInteger(n) || n < 1 || n > 80)) {
      throw new Error('号码须为1～80的整数');
    }
    return [...new Set(values)].sort((a, b) => a - b);
  }

  function parse(text) {
    const tokens = String(text).normalize('NFKC').trim().split(/[\s,，、;；]+/u);
    if (!tokens[0]) throw new Error('请至少输入一个号码');
    if (tokens.some(t => !/^\d{1,2}$/.test(t))) {
      throw new Error('请用空格、逗号或换行分隔号码，号码须为1～80的整数');
    }
    return numbers(tokens.map(Number));
  }

  function normalize(pools) {
    if (!Array.isArray(pools)) throw new Error('号码池列表无效');
    const ids = new Set();
    return pools.map(pool => {
      if (!pool || typeof pool.id !== 'string' || !pool.id || ids.has(pool.id)) {
        throw new Error('每个号码池必须有唯一标识，不能重复计入同一个池');
      }
      if (typeof pool.label !== 'string' || !pool.label.trim()) throw new Error('号码池名称不能为空');
      ids.add(pool.id);
      const source = {};
      for (const key of ['issue', 'archive', 'strategy', 'sha256', 'kind', 'captured_at']) {
        if (typeof pool.source?.[key] === 'string') source[key] = pool.source[key];
      }
      return {id: pool.id, label: pool.label.trim(), numbers: numbers(pool.numbers), source};
    });
  }

  // A saved snapshot has one identity even when selected from several places.
  function mergePools(...groups) {
    const pools = new Map();
    for (const group of groups) for (const pool of normalize(group)) {
      if (!pools.has(pool.id)) pools.set(pool.id, pool);
    }
    return [...pools.values()];
  }

  function savedState(raw) {
    if (raw === null) return null;
    const state = JSON.parse(raw);
    if (!state || state.version !== 2 || !Array.isArray(state.selected_ids) ||
        !Number.isInteger(state.minimum) || state.minimum < 1) throw new Error('保存格式无效');
    const pools = normalize(state.pools), ids = new Set(pools.map(p => p.id));
    if (new Set(state.selected_ids).size !== state.selected_ids.length ||
        state.selected_ids.some(id => !ids.has(id))) throw new Error('保存的选择无效');
    return {pools, selected: state.selected_ids.map(id => pools.find(p => p.id === id)), minimum: state.minimum};
  }

  function drawContext(draw, pools) {
    if (draw === null) return null;
    if (!draw || typeof draw.issue !== 'string' || !/^\d{7}$/.test(draw.issue)) {
      throw new Error('开奖对照须指定有效的7位期号');
    }
    const ns = draw.numbers === null ? null : numbers(draw.numbers);
    if (ns !== null && (ns.length !== 20 || draw.numbers.length !== 20)) {
      throw new Error('开奖对照须有20个不同的有效开奖号');
    }
    const sourceIssues = [...new Set(pools.map(p => p.source.issue).filter(Boolean))].sort();
    return {issue: draw.issue, date: typeof draw.date === 'string' ? draw.date : null,
      status: ns === null ? 'pending' : 'settled', numbers: ns,
      scope: '仅与页面当前查看期号的开奖号对照，不拼接不同期的命中。',
      source_issues: sourceIssues, cross_issue: sourceIssues.some(issue => issue !== draw.issue),
      other_issue_pool_count: pools.filter(p => p.source.issue && p.source.issue !== draw.issue).length};
  }

  function analyze(input, minimum = 2, draw = null) {
    if (!Number.isInteger(minimum) || minimum < 1) throw new Error('最低频次须为正整数');
    const pools = normalize(input), count = pools.length;
    const context = drawContext(draw, pools);
    const winners = context?.numbers === null || !context ? null : new Set(context.numbers);
    const threshold = Math.min(minimum, count || 1);
    const membership = new Map(), identical = new Map();
    for (const pool of pools) {
      const key = pool.numbers.join(',');
      if (!identical.has(key)) identical.set(key, []);
      identical.get(key).push(pool.id);
      for (const n of pool.numbers) {
        if (!membership.has(n)) membership.set(n, []);
        membership.get(n).push(pool.id);
      }
    }
    const rows = [...membership].map(([number, present]) => {
      const found = new Set(present);
      return {number, pool_count: present.length, pool_fraction: present.length / count,
        in_all: present.length === count, draw_hit: winners === null ? null : winners.has(number), present_pool_ids: present,
        missing_pool_ids: pools.filter(p => !found.has(p.id)).map(p => p.id)};
    }).sort((a, b) => b.pool_count - a.pool_count || a.number - b.number);
    const common = rows.filter(row => row.in_all), high = rows.filter(row => row.pool_count >= threshold);
    const review = selected => ({number_count: selected.length,
      hit_count: winners === null ? null : selected.filter(row => row.draw_hit).length,
      hit_numbers: winners === null ? null : selected.filter(row => row.draw_hit).map(row => row.number).sort((a, b) => a - b),
      non_hit_numbers: winners === null ? null : selected.filter(row => !row.draw_hit).map(row => row.number).sort((a, b) => a - b)});
    return {schema_version: 2, pool_count: count, pools,
      distinct_number_sets: identical.size,
      identical_pool_groups: [...identical.values()].filter(ids => ids.length > 1),
      common_numbers: common.map(row => row.number),
      union_numbers: [...membership.keys()].sort((a, b) => a - b),
      minimum_pool_count: threshold,
      ranked_numbers: rows, high_frequency_numbers: high,
      draw_comparison: context, common_review: review(common), high_frequency_review: review(high), union_review: review(rows),
      frequency_basis: '每个所选池内去重后计1次；不同池分别计数；同频按号码升序。',
      scope: '用户所选号码池的集合分析，不是新发布预测或独立专家证据。'};
  }

  function csv(result) {
    const labels = new Map(result.pools.map(pool => [pool.id, pool.label]));
    const cell = value => {
      let s = String(value);
      // User-supplied pool labels must remain text when opened in a spreadsheet.
      if (/^[=+@\-\t\r]/.test(s)) s = "'" + s;
      return '"' + s.replaceAll('"', '""') + '"';
    };
    const rows = [['号码', '出现池数', '所选池数', '频率', '全部池共有', '包含它的池', '未包含它的池', '开奖对照期号', '是否开出'],
      ...result.ranked_numbers.map(row => [String(row.number).padStart(2, '0'), row.pool_count,
        result.pool_count, row.pool_fraction, row.in_all ? '是' : '否',
        row.present_pool_ids.map(id => labels.get(id)).join('；'),
        row.missing_pool_ids.map(id => labels.get(id)).join('；'), result.draw_comparison?.issue || '',
        row.draw_hit === null ? '待开奖/未指定对照' : row.draw_hit ? '是' : '否'])];
    return '\ufeff' + rows.map(row => row.map(cell).join(',')).join('\r\n');
  }

  function vueMixin() {
    return {
      data() { return {savedPools: [], selectedPools: [], poolSearch: '', poolSavedSearch: '', poolMinCount: 2,
        poolCustomName: '', poolCustomText: '', poolError: '', poolStorageNotice: '',
        poolStorageReady: false, poolStorageBlocked: false, poolLegacyImported: false,
        dailyPoolSnapshot: null, poolDailyBusy: false, poolDailyError: '', poolDailyMissing: false,
        poolCatalogSeq: 0}; },
      computed: {
        poolChoices() {
          const snapshots = [];
          if (this.dailyPoolSnapshot?.issue === this.data.issue) snapshots.push(this.dailyPoolSnapshot);
          snapshots.push(this.data);
          return mergePools(...snapshots.filter(d => d?.archive_id && d.strategies).map(d =>
            d.strategies.map(s => ({
              id: JSON.stringify(['archive', d.issue, d.archive_id, s.name]),
              label: d.issue + ' · ' + this.sourceName(d.provenance?.kind) +
                (d.archive_id === 'daily' ? '' : ' [' + d.archive_id + ']') + ' · ' + this.strategyName(s.name),
              numbers: s.unique_numbers,
              source: {issue: d.issue, archive: d.archive_id, strategy: s.name,
                sha256: d.provenance?.sha256 || '', kind: d.provenance?.kind || 'saved'}
            }))));
        },
        dailyPoolChoices() { return this.poolChoices.filter(p => p.source.archive === 'daily'); },
        otherPoolChoices() { return this.poolChoices.filter(p => p.source.archive !== 'daily'); },
        filteredDailyPoolChoices() { return this.filteredPoolChoices.filter(p => p.source.archive === 'daily'); },
        filteredOtherPoolChoices() { return this.filteredPoolChoices.filter(p => p.source.archive !== 'daily'); },
        filteredPoolChoices() {
          const query = this.poolSearch.trim().toLowerCase();
          if (/^\d{1,2}$/.test(query)) return this.poolChoices.filter(p => p.numbers.length === Number(query));
          return this.poolChoices.filter(p => !query ||
            (p.label + ' ' + p.source.strategy + ' ' + p.numbers.length).toLowerCase().includes(query));
        },
        filteredSavedPools() {
          const query = this.poolSavedSearch.trim().toLowerCase();
          return this.savedPools.filter(p => !query ||
            (p.label + ' ' + (p.source.strategy || '')).toLowerCase().includes(query));
        },
        selectedPoolIds() { return new Set(this.selectedPools.map(p => p.id)); },
        poolThreshold: {
          get() { return Math.min(Math.max(1, this.poolMinCount), this.selectedPools.length || 1); },
          set(value) { this.poolMinCount = Number(value); }
        },
        poolAnalysis() {
          const draw = this.data.issue ? {issue: this.data.issue, date: this.data.draw_date, numbers: this.data.draw_numbers ?? null} : null;
          return analyze(this.selectedPools, this.poolThreshold, draw);
        },
        poolLabels() { return new Map(this.selectedPools.map(p => [p.id, p.label])); }
      },
      watch: {
        savedPools: {deep: true, handler() { this.persistPools(); }},
        selectedPools: {deep: true, handler() { this.persistPools(); }},
        poolMinCount() { this.persistPools(); }
      },
      methods: {
        resetDailyPoolCatalog() {
          this.poolCatalogSeq++; this.dailyPoolSnapshot = null;
          this.poolDailyBusy = false; this.poolDailyError = ''; this.poolDailyMissing = false;
        },
        async loadDailyPoolCatalog() {
          const seq = ++this.poolCatalogSeq, data = this.data, issue = data.issue;
          this.poolDailyError = ''; this.poolDailyMissing = false;
          if (!issue) { this.resetDailyPoolCatalog(); return; }
          if (data.archive_id === 'daily') {
            this.dailyPoolSnapshot = data; this.poolDailyBusy = false; return;
          }
          // Daily archives are immutable. Reuse the actual same-issue snapshot
          // while changing the reviewed manual plan; never replace that plan.
          if (this.dailyPoolSnapshot?.issue === issue) { this.poolDailyBusy = false; return; }
          this.dailyPoolSnapshot = null;
          if (!data.sources?.some(s => s.id === 'daily')) {
            this.poolDailyBusy = false; this.poolDailyMissing = true; return;
          }
          this.poolDailyBusy = true;
          try {
            // Use the page's FIFO reader, shared with other archive/report reads.
            const daily = await this.read('/api/recommendations/issues/' + encodeURIComponent(issue) + '?archive=daily');
            if (seq !== this.poolCatalogSeq || this.data.issue !== issue) return;
            if (daily.issue !== issue || daily.archive_id !== 'daily' || !Array.isArray(daily.strategies)) {
              throw new Error('返回的自动档案与当前期号不一致');
            }
            this.dailyPoolSnapshot = daily;
          } catch (e) {
            if (seq === this.poolCatalogSeq) this.poolDailyError = '本期自动冻结号码池加载失败：' + e.message;
          } finally { if (seq === this.poolCatalogSeq) this.poolDailyBusy = false; }
        },
        addPools(pools) {
          const incoming = normalize(pools);
          this.savedPools = mergePools(this.savedPools, incoming);
          const saved = new Map(this.savedPools.map(p => [p.id, p]));
          this.selectedPools = mergePools(this.selectedPools, incoming.map(p => saved.get(p.id)));
        },
        togglePool(pool) {
          this.poolError = '';
          if (this.selectedPoolIds.has(pool.id)) this.removePool(pool.id);
          else this.addPools([pool]);
        },
        selectAllPools() {
          this.poolError = '';
          this.addPools(this.poolChoices);
        },
        removePool(id) { this.selectedPools = this.selectedPools.filter(p => p.id !== id); },
        clearCurrentPools() {
          const ids = new Set(this.poolChoices.map(p => p.id));
          this.selectedPools = this.selectedPools.filter(p => !ids.has(p.id));
        },
        clearPools() { this.selectedPools = []; this.poolError = ''; },
        addCustomPool() {
          this.poolError = '';
          try {
            const ns = parse(this.poolCustomText);
            const label = this.poolCustomName.trim() || '手动号码池 ' + (this.savedPools.filter(p => p.source.kind === 'custom').length + 1);
            // Custom sources have independent identities even when their contents match.
            this.addPools([{id: 'custom:' + crypto.randomUUID(),
              label, numbers: ns, source: {kind: 'custom', captured_at: new Date().toISOString()}}]);
            this.poolCustomName = ''; this.poolCustomText = '';
          } catch (e) { this.poolError = e.message; }
        },
        poolMembership(ids) { return ids.length ? ids.map(id => this.poolLabels.get(id)).join('；') : '无'; },
        poolDrawHit(n) { return this.poolAnalysis.draw_comparison?.numbers?.includes(n) ?? null; },
        poolDrawLabel(n) {
          const context = this.poolAnalysis.draw_comparison, hit = this.poolDrawHit(n);
          return this.pad(n) + ' · ' + (context ? context.issue + '期 · ' : '') + (hit === null ? '待开奖' : hit ? '已开出' : '未开出');
        },
        persistPools() {
          if (!this.poolStorageReady || this.poolStorageBlocked) return;
          try {
            // Merge before writing so an older open tab cannot erase pools added in another tab.
            const previous = savedState(localStorage.getItem(STORAGE_KEY));
            const pools = mergePools(previous?.pools || [], this.savedPools, this.selectedPools);
            localStorage.setItem(STORAGE_KEY, JSON.stringify({version: 2, pools,
              selected_ids: this.selectedPools.map(p => p.id), minimum: this.poolMinCount}));
            if (pools.length !== this.savedPools.length) this.savedPools = pools;
            this.poolStorageNotice = '';
            if (this.poolLegacyImported) {
              try { sessionStorage.removeItem(LEGACY_STORAGE_KEY); this.poolLegacyImported = false; }
              catch (_) { /* Durable data is already saved; retry legacy cleanup on the next write. */ }
            }
          }
          catch (_) { this.poolStorageNotice = '浏览器存储不可用；本次选择仍可分析、导出，刷新后可能丢失。'; }
        },
        restorePools() {
          let saved = null;
          try {
            saved = savedState(localStorage.getItem(STORAGE_KEY));
            if (saved) {
              this.savedPools = saved.pools; this.selectedPools = saved.selected; this.poolMinCount = saved.minimum;
            }
          } catch (_) {
            // Keep unrecognized/corrupted data intact instead of overwriting it with an empty library.
            this.poolStorageBlocked = true;
            this.poolStorageNotice = '已保存号码池无法读取，原存储已保留；本次新增与选择仅在页面内有效，可先导出备份。';
          }
          try {
            const raw = sessionStorage.getItem(LEGACY_STORAGE_KEY);
            if (raw !== null) {
              const legacy = JSON.parse(raw);
              if (!legacy || !Number.isInteger(legacy.minimum) || legacy.minimum < 1) throw new Error('旧选择无效');
              const result = analyze(legacy.pools, legacy.minimum);
              this.savedPools = mergePools(this.savedPools, result.pools);
              if (!saved) { this.selectedPools = result.pools; this.poolMinCount = legacy.minimum; }
              this.poolLegacyImported = true;
            }
          } catch (_) {
            if (!this.poolStorageNotice) this.poolStorageNotice = '旧标签页的选择无法校验，原数据已保留；已保存号码池不受影响。';
          }
          this.poolStorageReady = true;
          if (this.poolLegacyImported) this.persistPools();
        },
        downloadPoolIntersection(format) {
          const result = this.poolAnalysis;
          if (!result.pool_count) return;
          const name = 'pool-intersection-' + new Date().toISOString().replaceAll(':', '-');
          if (format === 'csv') this.save(new Blob([csv(result)], {type: 'text/csv;charset=utf-8'}), name + '.csv');
          else this.save(new Blob([JSON.stringify({...result, analyzed_at: new Date().toISOString()}, null, 2)],
            {type: 'application/json'}), name + '.json');
        }
      },
      mounted() { this.restorePools(); }
    };
  }
  return {parse, normalize, analyze, csv, vueMixin};
});
