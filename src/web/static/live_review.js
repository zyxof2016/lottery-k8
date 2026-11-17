/* Actual frozen publications only; the trial page links back to /reviews for single-issue detail. */
window.LiveReviewMixin = {
  data() {
    return {liveReport: null, liveLimit: 30, liveStrategy: 'efficiency:model:4', liveBusy: false, liveError: '',
      pool11TrialReport: null, pool11TrialIssue: '', pool11TrialBusy: false, pool11TrialError: '',
      jackpotTrialReport: null, jackpotTrialIssue: '', jackpotTrialBusy: false, jackpotTrialError: '',
      jackpotPlanKey: 'jackpot_balanced_11'};
  },
  computed: {
    livePublishedRows() { return (this.liveReport?.rows || []).filter(r => r.status !== 'missing'); },
    liveSelectedStats() { return this.liveReport?.strategies.find(s => s.name === this.liveStrategy); },
    pool11TrialPeriod() {
      return this.pool11TrialReport?.periods.find(r => r.issue === this.pool11TrialIssue) || this.pool11TrialReport?.periods[0] || null;
    },
    jackpotTrialPeriod() {
      return this.jackpotTrialReport?.periods.find(r => r.issue === this.jackpotTrialIssue) || this.jackpotTrialReport?.periods[0] || null;
    },
    jackpotSelectedPlan() {
      return this.jackpotTrialPeriod?.rows.find(r => r.key === this.jackpotPlanKey) || this.jackpotTrialPeriod?.rows[0] || null;
    },
    jackpotLatestSettled() {
      return this.jackpotTrialReport?.periods.find(p => p.status === 'settled' && p.eligible) || null;
    },
    jackpotLatestSettledPlan() {
      return this.jackpotLatestSettled?.rows.find(r => r.key === 'jackpot_balanced_11') || null;
    },
    jackpotPendingPeriod() {
      return this.jackpotTrialReport?.periods.find(p => p.status === 'pending' && p.timing_eligible) || null;
    },
    jackpotTicketReviewPeriod() {
      return this.jackpotTrialReport?.ticket_review?.periods.find(p => p.issue === this.jackpotTrialPeriod?.issue) || null;
    },
    jackpotTicketReview() {
      return this.jackpotTicketReviewPeriod?.rows.find(r => r.key === this.jackpotSelectedPlan?.key) || null;
    },
    jackpotDeepPlan() {
      return this.jackpotTrialReport?.deep_review?.periods.find(p => p.issue === this.jackpotTrialPeriod?.issue)
        ?.rows.find(r => r.key === this.jackpotSelectedPlan?.key) || null;
    },
    jackpotDeepSummary() {
      return this.jackpotTrialReport?.deep_review?.summaries.find(r => r.key === this.jackpotSelectedPlan?.key) || null;
    },
    jackpotUsageText() {
      const period = this.jackpotTrialPeriod;
      if (!period) return '';
      if (period.status === 'settled') return '已开奖，仅供复盘；这是该期原始冻结票组。';
      return period.timing_eligible ? '待开奖，以下为本期事前冻结票组；尚无命中或奖金结果。' : '事前校验未通过，仅供查看，不作为有效推荐。';
    },
  },
  methods: {
    async loadJackpotTrial() {
      this.jackpotTrialBusy = true; this.jackpotTrialError = '';
      try {
        this.jackpotTrialReport = await this.read('/api/recommendations/jackpot-trial?limit=' + this.liveLimit);
        if (!this.jackpotTrialReport.periods.some(p => p.issue === this.jackpotTrialIssue)) {
          this.jackpotTrialIssue = this.jackpotTrialReport.periods[0]?.issue || '';
        }
      } catch (e) { this.jackpotTrialReport = null; this.jackpotTrialError = e.message; }
      finally { this.jackpotTrialBusy = false; }
    },
    async copyJackpotTickets() {
      const plan = this.jackpotSelectedPlan, period = this.jackpotTrialPeriod;
      if (!plan || !period) return;
      const text = period.issue + '期 · ' + plan.label + '\n' + this.jackpotUsageText + '\n选十11注，每注1倍，共22元\n' +
        plan.tickets.map((t,i) => '第' + (i+1) + '注：' + this.nums(t)).join('\n') +
        '\n头奖目标为单注选十中十，浮动奖额；研究票组，不保证中奖。\n原始档案摘要：' + period.source_sha256;
      try { await navigator.clipboard.writeText(text); this.reviewNotice = '已复制完整11注头奖票组，共22元。'; }
      catch (e) { this.reviewNotice = '复制失败，请直接选中下方11注号码复制。'; }
    },
    jackpotPrizeSplit(key) {
      return this.jackpotTicketReviewPeriod?.rows.find(r => r.key === key)?.prize_split || null;
    },
    jackpotRowBand(plan) {
      const range = this.jackpotTrialReport?.deep_review?.periods
        .find(p => p.issue === this.jackpotTrialPeriod?.issue)
        ?.rows.find(r => r.key === plan?.key)?.max_hits_reference?.central95_max_hits_range;
      if (!range || range.length !== 2 || plan?.max_hits == null) return '';
      if (plan.max_hits > range[1]) return '高于常见范围';
      if (plan.max_hits < range[0]) return '低于常见范围';
      return '落在常见范围';
    },
    async viewJackpotPlan(key) {
      if (!this.jackpotTrialPeriod?.rows.some(r => r.key === key)) return;
      this.jackpotPlanKey = key;
      await Vue.nextTick();
      const node = document.getElementById('jackpot-selected-plan');
      node?.scrollIntoView({block:'start'});
      node?.focus({preventScroll:true});
    },
    async loadPool11Trial() {
      this.pool11TrialBusy = true; this.pool11TrialError = '';
      try {
        this.pool11TrialReport = await this.read('/api/recommendations/pool11-trial?limit=' + this.liveLimit);
        if (!this.pool11TrialReport.periods.some(p => p.issue === this.pool11TrialIssue)) {
          this.pool11TrialIssue = this.pool11TrialReport.periods[0]?.issue || '';
        }
      }
      catch (e) { this.pool11TrialReport = null; this.pool11TrialError = e.message; }
      finally { this.pool11TrialBusy = false; }
    },
    async loadLiveReview() {
      this.liveBusy = true;
      this.liveError = '';
      try {
        this.liveReport = await this.read('/api/recommendations/live-review?limit=' + this.liveLimit);
        const names = this.liveReport.strategies.map(s => s.name);
        if (names.length && !names.includes(this.liveStrategy)) {
          this.liveStrategy = names.includes('fusion_adaptive') ? 'fusion_adaptive' : names[0];
        }
      } catch (e) {
        this.liveReport = null;
        this.liveError = e.message;
      } finally { this.liveBusy = false; }
    },
    liveIssueLink(issue) {
      return '/reviews?' + new URLSearchParams({issue, archive: 'daily', strategy: this.liveStrategy}) + '#ticket-review';
    },
    trialPools(pools) {
      this.addPools(pools);
      this.persistPools();
      this.reviewNotice = '已加入号码池交集（' + pools.length + '池），可在复盘页的“号码池交集”中查看。';
    },
    downloadLiveReview() {
      if (!this.liveReport) return;
      this.save(new Blob([JSON.stringify(this.liveReport, null, 2)], {type: 'application/json'}),
        'actual-frozen-review-' + this.liveReport.window_last_issue + '.json');
    },
  },
};
