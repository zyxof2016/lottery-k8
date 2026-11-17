/* Follow actual signed research candidates; retain the original trial order. */
window.ProspectiveReviewMixin = {
  data() {
    return {prospectiveReport: null, prospectiveError: '', prospectiveBusy: false,
      prospectiveIssue: '', prospectiveSize: 20, prospectiveConsensusMode: 'all', prospectiveLimit: 120,
      prospectiveExportBusy: false, prospectiveExportError: ''};
  },
  computed: {
    prospectivePeriod() { return this.prospectiveReport?.periods.find(p => p.issue === this.prospectiveIssue); },
    prospectiveCalibration() { return this.prospectiveReport?.calibration || null; },
    prospectiveWindowScope() { return this.prospectiveReport?.review_window || null; },
    prospectiveCoverage() { return this.prospectiveReport?.coverage_audit || null; },
    prospectiveCoverageRows() {
      return (this.prospectiveCoverage?.periods.find(p => p.issue === this.prospectiveIssue)?.rows || [])
        .filter(r => r.size === this.prospectiveSize);
    },
    prospectiveCoverageSummaries() {
      return (this.prospectiveCoverage?.summaries || []).filter(r => r.size === this.prospectiveSize);
    },
    prospectiveCalibrationPeriod() {
      return this.prospectiveCalibration?.periods.find(p => p.issue === this.prospectiveIssue) || null;
    },
    prospectiveRows() { return (this.prospectivePeriod?.rows || []).filter(r => r.size === this.prospectiveSize); },
    prospectiveSummaries() { return (this.prospectiveReport?.summaries || []).filter(r => r.size === this.prospectiveSize); },
    prospectiveStability() { return (this.prospectiveReport?.stability || []).filter(r => r.size === this.prospectiveSize); },
    prospectiveReplacements() { return (this.prospectivePeriod?.replacements || []).filter(r => r.size === this.prospectiveSize); },
    prospectiveReplacementSummaries() { return (this.prospectiveReport?.replacement_summaries || []).filter(r => r.size === this.prospectiveSize); },
    prospectiveOverlap() { return (this.prospectivePeriod?.source_overlap || []).filter(r => r.size === this.prospectiveSize); },
    prospectiveWinningMatrix() {
      const period = this.prospectivePeriod;
      if (!period?.draw_numbers) return [];
      return period.draw_numbers.map(number => ({number, cells: this.prospectiveMatrixModels.map(model => {
        const row = model.ranked_numbers.find(r => r.number === number);
        return {key: model.key, rank: row?.rank, selected: row?.selected, exposure: row?.exposure,
          eligible: model.eligible};
      })}));
    },
    prospectiveMatrixModels() { return this.prospectiveRows.filter(r => r.family !== 'allocation'); },
    prospectiveConsensusBase() {
      const sources = this.prospectiveRows.filter(r => r.timing_eligible &&
        (r.family === 'number_model' || r.key === 'model:' + this.prospectiveSize));
      return sources.length === 4 ? sources : [];
    },
    prospectiveFlatSources() {
      return this.prospectiveConsensusBase.filter(r => r.score_evidence?.available && r.score_evidence.flat);
    },
    prospectiveConsensusSources() {
      return this.prospectiveConsensusMode === 'exclude_flat' ? this.prospectiveConsensusBase.filter(r =>
        !(r.score_evidence?.available && r.score_evidence.flat)) : this.prospectiveConsensusBase;
    },
    prospectiveConsensus() {
      const sources = this.prospectiveConsensusSources;
      if (!sources.length) return [];
      const frequency = new Map();
      for (const source of sources) for (const n of new Set(source.summary.unique_numbers)) {
        frequency.set(n, (frequency.get(n) || 0) + 1);
      }
      const draw = this.prospectivePeriod.draw_numbers;
      const base = sources.find(r => r.family === 'baseline').summary.unique_numbers;
      return Array.from({length: sources.length}, (_, i) => i+1).map(minimum => {
        const numbers = [...frequency].filter(([, count]) => count >= minimum).map(([n]) => n).sort((a, b) => a - b);
        const hits = draw ? numbers.filter(n => draw.includes(n)) : null;
        return {minimum, poolCount: sources.length, numbers, hits, precision: hits && numbers.length ? hits.length / numbers.length : null,
          lostFusionHits: draw ? base.filter(n => draw.includes(n) && !numbers.includes(n)) : null};
      });
    },
  },
  methods: {
    trialAutomationName(status) {
      return {frozen: '本期已自动冻结', already_frozen: '本期完整签署已核对', unconfigured: '尚未配置',
        disabled: '已停用', waiting_for_history: '等待昨日完整开奖', waiting_for_daily: '等待本期每日档案',
        missed_cutoff: '已过截止，禁止补发', partial: '部分成功，等待重试', failed: '失败，请查看原因',
        unavailable: '状态暂不可读'}[status] || status || '尚未读取';
    },
    async loadProspectiveReview() {
      const request = this._prospectiveRequest = (this._prospectiveRequest || 0)+1;
      const limit = this.prospectiveLimit;
      this.prospectiveBusy = true; this.prospectiveError = '';
      try {
        const report = await this.read('/api/recommendations/prospective-review?limit=' + limit +
          '&compact=true' + (this.prospectiveIssue ? '&detail_issue=' + encodeURIComponent(this.prospectiveIssue) : ''));
        if (request !== this._prospectiveRequest) return;
        this.prospectiveReport = report;
        const periods = this.prospectiveReport.periods;
        if (report.delivery?.mode === 'selected_period') {
          this.prospectiveIssue = report.delivery.selected_issue || '';
        } else if (!periods.some(p => p.issue === this.prospectiveIssue)) {
          this.prospectiveIssue = (periods.find(p => p.status === 'settled') || periods[0])?.issue || '';
        }
      } catch (e) {
        if (request === this._prospectiveRequest) { this.prospectiveError = e.message; this.prospectiveReport = null; }
      }
      finally { if (request === this._prospectiveRequest) this.prospectiveBusy = false; }
    },
    prospectivePair(key, reference) {
      return this.prospectiveReport?.comparisons.find(p => p.key === key && p.reference === reference);
    },
    addProspectivePool(row) {
      this.addPools([row.pool]);
      this.persistPools();
      location.href = '/reviews?' + new URLSearchParams({issue: row.issue, archive: 'daily'}) + '#pool-intersection';
    },
    async downloadProspectiveReview() {
      if (!this.prospectiveReport || this.prospectiveBusy || this.prospectiveExportBusy) return;
      const snapshot = this.prospectiveReport;
      const limit = this.prospectiveWindowScope?.requested_limit || this.prospectiveLimit;
      this.prospectiveExportBusy = true; this.prospectiveExportError = '';
      try {
        const report = snapshot.delivery ? await this.read('/api/recommendations/prospective-review?limit=' + limit) : snapshot;
        if (snapshot !== this.prospectiveReport || report.delivery ||
            report.content_sha256 !== snapshot.content_sha256 ||
            report.calibration?.content_sha256 !== snapshot.calibration?.content_sha256 ||
            report.review_window?.content_sha256 !== snapshot.review_window?.content_sha256 ||
            report.coverage_audit?.content_sha256 !== snapshot.coverage_audit?.content_sha256 ||
            !report.periods.every(p => Array.isArray(p.rows))) {
          throw Error('报告来源已变化或明细不完整，请刷新后重新导出。');
        }
        this.save(new Blob([JSON.stringify(report, null, 2)], {type: 'application/json'}),
          'prospective-trials-' + (report.periods[0]?.issue || 'empty') + '-window' + limit + '.json');
      } catch (e) { this.prospectiveExportError = e.message; }
      finally { this.prospectiveExportBusy = false; }
    },
  },
};
