/* Navigation and loading state for the single-issue review page. */
(function (root) {
  // Sections that moved off /reviews; old bookmarks keep working.
  const researchAnchors = new Set([
    'research-reports', 'pool11-coverage-report', 'cross-pool-report', 'ranking-quality-report',
    'pool-coverage-report', 'efficiency-report', 'concentration-compare', 'prize-objectives',
    'cross-pool-tiers', 'cross-pool-thresholds', 'cross-pool-holdout', 'cross-pool-all-rules',
    'cross-pool-gate', 'cross-report-size', 'rank-quality-comparison', 'ranking-gate', 'rank-quality-inference',
    'coverage-targets', 'complementarity-study', 'complementarity-holdout'
  ]);
  const trialPrefixes = ['live-', 'compound11-', 'jackpot-', 'pool11-trial', 'prospective-', 'model-calibration',
    'calibration-', 'trial-automation'];
  const rankAnchors = new Set(['rank-quality', 'winning-rank-positions', 'rank-quality-topk', 'rank-quality-pending']);

  function movedAnchor(id, issue) {
    if (researchAnchors.has(id) || id.startsWith('coverage-target')) return '/research#' + id;
    if (trialPrefixes.some(prefix => id.startsWith(prefix))) return '/trials#' + id;
    if (rankAnchors.has(id)) return '/pools' + (issue ? '?issue=' + encodeURIComponent(issue) : '');
    return null;
  }

  root.ReviewControlsMixin = {
    data() {
      return {strategySearch: '', strategyMaxCost: 0, reviewNotice: '', strategyShowAll: false};
    },
    computed: {
      filteredStrategies() {
        const query = this.strategySearch.trim().toLowerCase();
        return (this.data.strategies || []).filter(s =>
          (!query || (this.strategyName(s.name) + ' ' + s.name).toLowerCase().includes(query)) &&
          (!this.strategyMaxCost || s.cost <= this.strategyMaxCost));
      },
      visibleStrategies() { return this.filteredStrategies.slice(0, this.strategyShowAll ? undefined : 12); },
      latestSettledIssue() { return this.index.issues.find(p => p.status === 'settled')?.issue; },
      latestPendingIssue() { return this.index.issues.find(p => p.status === 'pending')?.issue; },
    },
    methods: {
      async refreshReviews() {
        if (this.busy) return;
        const initialSeq = this.seq;
        let archiveRequestStarted = false;
        this.busy = true; this.error = '';
        try {
          const index = await this.read('/api/recommendations/issues');
          if (initialSeq !== this.seq) return;
          this.index = index;
          if (!this.issue) this.issue = new URLSearchParams(location.search).get('issue') || this.index.issues[0]?.issue || '';
          if (this.issue) { archiveRequestStarted = true; await this.loadIssue(true, new URLSearchParams(location.search).get('strategy')); }
        } catch (e) { if (initialSeq === this.seq) this.error = e.message; }
        finally { if (!archiveRequestStarted && initialSeq === this.seq) this.busy = false; }
        await this.followReviewAnchor();
      },
      async loadReviewIssue(keep = false, strategy = null) {
        const seq = ++this.seq, requestedIssue = this.issue;
        if (!keep) this.archive = '';
        this.busy = true; this.error = ''; this.reviewNotice = '';
        try {
          const q = new URLSearchParams();
          if (keep && this.archive) q.set('archive', this.archive);
          if (strategy) q.set('strategy', strategy);
          const data = await this.read('/api/recommendations/issues/' + encodeURIComponent(requestedIssue) + '?' + q);
          if (seq !== this.seq) return;
          this.data = data; this.archive = data.archive_id || ''; this.ticketPage = 0;
          const params = new URLSearchParams({issue: requestedIssue});
          if (this.archive) params.set('archive', this.archive);
          if (data.strategy) params.set('strategy', data.strategy);
          history.replaceState(null, '', '/reviews?' + params + location.hash);
          await this.loadDailyPoolCatalog?.();
        } catch (e) {
          if (seq === this.seq) {
            this.data = {}; this.resetDailyPoolCatalog?.();
            this.error = '未能读取' + requestedIssue + '期：' + e.message + '。请重试或切换期号。';
          }
        } finally { if (seq === this.seq) this.busy = false; }
      },
      async openReviewIssue(issue) {
        if (!issue || this.busy) return;
        this.issue = issue; this.archive = '';
        await this.loadIssue();
      },
      async followReviewAnchor() {
        let id;
        try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
        if (!id) return;
        const moved = movedAnchor(id, this.issue);
        if (moved) { location.replace(moved); return; }
        await Vue.nextTick();
        const target = document.getElementById(id);
        if (!target) return;
        for (let node = target; node; node = node.parentElement) if (node.tagName === 'DETAILS') node.open = true;
        target.scrollIntoView();
      },
      async copyReviewNumbers(numbers, label = '号码') {
        this.reviewNotice = '';
        try {
          await navigator.clipboard.writeText(this.nums(numbers));
          this.reviewNotice = '已复制' + label + '（' + numbers.length + '个不同号码）；完整票组请按逐注记录查看。';
        } catch (_) { this.reviewNotice = '未能访问剪贴板，请直接选中号码复制。'; }
      },
    },
    mounted() {
      this._reviewHashListener = () => this.followReviewAnchor();
      window.addEventListener('hashchange', this._reviewHashListener);
    },
    beforeUnmount() { window.removeEventListener('hashchange', this._reviewHashListener); },
  };
  root.ReviewControlsMixin.movedAnchor = movedAnchor;
})(typeof window !== 'undefined' ? window : globalThis);
