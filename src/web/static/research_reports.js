/* Completed historical research reports: one loader, one summary row per report, full detail on demand. */
(function (root) {
  const REPORTS = [
    ['pool11Report', 'pool11-coverage', '11号池覆盖'],
    ['efficiency', 'efficiency', '少注与回本'], ['poolReport', 'pool-coverage', '小池围选'],
    ['rankReport', 'rank-focus', '排名质量'], ['crossReport', 'cross-pool', '交叉验证']
  ];
  root.ResearchReportsMixin = {
    data() {
      return {pool11Report: {available: false}, efficiency: {available: false}, poolReport: {available: false},
        rankReport: {available: false}, crossReport: {available: false}, crossSizes: [20, 30, 40, 50, 60, 70],
        crossReportSize: 30, historicalBusy: false, historicalLoaded: false, historicalErrors: []};
    },
    computed: {
      pool11Strategies() {
        const report = this.pool11Report.payload;
        return report ? [...report.protocol.baselines, ...report.protocol.candidates]
          .map(name => ({name, ...report.strategies[name]})) : [];
      },
      crossRows() {
        return Object.entries(this.crossReport.payload?.strategies || {}).filter(([n]) => this.crossReportSize === 0 ||
          this.crossReportSize === -1 && n.includes(':threshold:') ||
          this.crossReportSize > 0 && !n.includes(':threshold:') && n.endsWith(':' + this.crossReportSize))
          .map(([name, s]) => ({name, ...s}));
      },
      crossThresholds() {
        return Object.entries(this.crossReport.payload?.strategies || {}).filter(([n]) => n.includes(':threshold:'))
          .map(([name, s]) => ({name, ...s}));
      },
      researchConclusions() {
        const rows = [];
        const range = p => p.first_issue + '～' + p.last_issue;
        const pool11 = this.pool11Report.payload;
        if (pool11) rows.push({id: 'pool11-coverage-report', title: '11号池同22元覆盖', range: range(pool11), periods: pool11.periods,
          passed: pool11.historically_qualified_models.length > 0,
          conclusion: pool11.historically_qualified_models.length ? '有候选通过历史门槛，待未来确认' : '没有候选比原11号池多覆盖开奖号'});
        const complement = this.complementarityReport?.available && this.complementarityReport.payload;
        if (complement) rows.push({id: 'complementarity-study', title: '互补补号', range: range(complement), periods: complement.periods,
          passed: complement.historically_qualified_sizes.length > 0,
          conclusion: complement.historically_qualified_sizes.length ? complement.historically_qualified_sizes.join('、') + '号档通过历史门槛' : '同号数互补规则没有提高覆盖'});
        const cross = this.crossReport.payload;
        if (cross) rows.push({id: 'cross-pool-report', title: '多方案交叉、投票与去重', range: range(cross), periods: cross.periods,
          passed: cross.gate.qualified_sizes.length > 0,
          conclusion: cross.gate.qualified_sizes.length ? '留出段有档位通过，待未来确认' : '没有交叉规则在留出段胜过原融合或随机'});
        const rank = this.rankReport.payload;
        if (rank) rows.push({id: 'ranking-quality-report', title: '正则化重排', range: range(rank), periods: rank.periods,
          passed: rank.gate.historical_pass,
          conclusion: rank.gate.historical_pass ? '通过历史门槛，待未来确认' : '排名没有优于原融合和均匀排名'});
        const pool = this.poolReport.payload;
        if (pool) rows.push({id: 'pool-coverage-report', title: '小池围选', range: range(pool), periods: pool.periods, passed: false,
          conclusion: '全包含20号的前缀中位数：模型' + pool.minimum_prefix_summary.model['20'].median +
            '球，均匀' + pool.minimum_prefix_summary.uniform['20'].median + '球'});
        const eff = this.efficiency.payload;
        if (eff) rows.push({id: 'efficiency-report', title: '少注见奖与回本', range: range(eff), periods: eff.periods, passed: false,
          conclusion: '集中与分散只是结构取舍，平均固定奖金相同、长期期望亏损'});
        return rows;
      },
    },
    methods: {
      loadHistoricalReports(force = false) {
        if (this.historicalBusy) return this._historicalPromise;
        if (this.historicalLoaded && !force) return;
        this.historicalBusy = true; this.historicalErrors = [];
        this._historicalPromise = (async () => {
          try {
            for (const [key, path, label] of REPORTS) {
              try { this[key] = await this.read('/api/recommendations/' + path); }
              catch (e) { this.historicalErrors.push(label + '：' + e.message); }
            }
            this.historicalLoaded = !this.historicalErrors.length;
          } finally { this.historicalBusy = false; }
        })();
        return this._historicalPromise;
      },
      async followResearchAnchor() {
        let id;
        try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
        if (!id) return;
        await Vue.nextTick();
        const target = document.getElementById(id);
        if (!target) return;
        for (let node = target; node; node = node.parentElement) if (node.tagName === 'DETAILS') node.open = true;
        target.scrollIntoView();
      },
      crossEffect(s) {
        return !s ? '—' : this.dec(s.effect, 3) + (s.ci95 ? ' [' + s.ci95.map(v => this.dec(v, 3)).join(', ') + ']' : ' [不作推断]');
      },
      rankModelName(n) { return {fusion: '原自适应融合', ridge: '正则化重排候选（实验）', uniform: '同大小均匀排名'}[n] || n; },
      poolEffect(key) {
        const e = this.poolReport.payload.inference.comparisons[key];
        return this.dec(e.effect, 3) + (e.ci95 ? ' [' + e.ci95.map(v => this.dec(v, 3)).join(', ') + ']' : ' [区间不适用]');
      },
      effectText(key) {
        const e = this.efficiency.payload.inference.comparisons[key];
        return this.dec(e.effect, 3) + (e.ci95 ? ' [' + e.ci95.map(v => this.dec(v, 3)).join(', ') + ']' : ' [区间不适用]');
      },
      downloadPoolReport() { this.saveJSON(this.poolReport, 'pool-coverage-v1.json'); },
      downloadEfficiency() {
        this.saveJSON(this.efficiency, 'coverage-efficiency-v' + this.efficiency.payload.schema_version + '.json');
      },
    },
  };
})(typeof window !== 'undefined' ? window : globalThis);
