window.CoverageTargetsMixin = {
  data() {
    return {coverageTargets: null, coverageTargetHits: 15, coverageTargetPercent: 80,
      coverageTargetSize: 40, coverageTargetsError: '', complementarityReport: null, complementarityError: ''};
  },
  computed: {
    coverageTargetRequirement() {
      return this.coverageTargets?.requirements[String(this.coverageTargetHits)]?.[String(this.coverageTargetPercent)];
    },
    coverageTargetSelected() {
      return this.coverageTargets?.options.find(o => o.size === this.coverageTargetSize);
    },
  },
  methods: {
    async loadCoverageTargets() {
      try {
        this.coverageTargets = await this.read('/api/recommendations/coverage-targets');
        this.coverageTargetsError = '';
      } catch (e) { this.coverageTargets = null; this.coverageTargetsError = e.message; }
      try {
        this.complementarityReport = await this.read('/api/recommendations/complementarity');
        this.complementarityError = '';
      } catch (e) { this.complementarityReport = null; this.complementarityError = e.message; }
    },
    complementRuleName(name) {
      return {core30_balanced: '保留原30号＋补覆盖不足专家', core30_round_robin: '保留原30号＋专家轮流补号',
        core20_balanced: '保留20号＋平衡专家覆盖', core0_balanced: '直接平衡专家覆盖'}[name] || name;
    },
  },
};
