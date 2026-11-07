/* Formatting, naming and the shared read queue for the review, trial and research pages. */
(function (root) {
  const experts = {hot_number: '热号', cold_number: '冷号', omission: '遗漏', follow_last: '跟随上期',
    avoid_last_hot: '避开上期热号', odd_even_balance: '奇偶均衡', zone_rotation: '分区轮动'};
  const presets = {fusion_adaptive: '自适应融合', fusion_equal: '等权融合', rescue_all: '全部专家救援',
    rescue_random: '随机救援', weight_perturbed: '权重扰动', 'tradeoff:0': '完全侧重覆盖', 'tradeoff:1': '完全侧重证据',
    'preset:disjoint_5': '5注不重叠选十', 'preset:disjoint_6': '6注不重叠选十', 'preset:disjoint_11': '11注分散选十',
    'preset:full_coverage_8': '8注覆盖80号', 'preset:barbell_hedge': '杠铃组合（十+四）', 'preset:pick10_single_5': '首页5注选十',
    'preset:pick9_compound_10': '选九10码复式', 'preset:pick9_compound_11': '选九11码复式',
    'preset:pick10_compound_11': '选十11码复式', 'preset:compound11_return': '11号池回本组票（8＋1＋1＋1倍）',
    'preset:pick7_dantuo_2b12d': '选七2胆12拖'};

  function formatProbability(value) {
    if (value === null || value === undefined || typeof value !== 'number' ||
        !Number.isFinite(value) || value < 0 || value > 1) return '—';
    if (value === 0) return '0%';
    if (value === 1) return '100%';
    const percentage = value * 100;
    if (percentage < 0.01) return percentage.toExponential(3) + '%';
    if (percentage > 99.99) return '>99.99%';
    return percentage.toFixed(percentage < 0.1 ? 4 : 2) + '%';
  }

  root.ReviewCommonMixin = {
    methods: {
      read(url) {
        // The server has one calculation worker, shared by archives and reports.
        const result = Promise.resolve(this._reviewReadQueue).then(async () => {
          const response = await fetch(url);
          const data = await response.json();
          if (!response.ok) throw new Error(data.detail || '读取失败');
          return data;
        });
        // Keep a failure local to its caller; later reads must still proceed.
        this._reviewReadQueue = result.then(() => undefined, () => undefined);
        return result;
      },
      formatProbability,
      prob(v) { return formatProbability(v); },
      dec(v, d = 2) { return v === null || v === undefined ? '—' : Number(v).toFixed(d); },
      pct(v) { return v === null || v === undefined ? '—' : this.dec(v * 100, 1) + '%'; },
      pad(n) { return String(n).padStart(2, '0'); },
      nums(a) { return a === null || a === undefined ? '—' : a.length ? a.map(this.pad).join(' ') : '无'; },
      val(v) { return v === null || v === undefined ? '—' : v; },
      money(v) { return v === null || v === undefined ? '—' : '¥' + Number(v).toFixed(2); },
      fmt(v) { return v ? new Date(v).toLocaleString('zh-CN', {timeZone: 'Asia/Shanghai', hour12: false}) : '—'; },
      expertName(n) { return experts[n] || n; },
      sourceName(n) {
        return {daily: '每日自动冻结', interactive: '网页实际推荐留档', saved: '原有手动保存方案', research_trial: '事前研究池'}[n] || n;
      },
      statusName(n) {
        return {frozen: '已冻结', already_frozen: '本期已冻结', waiting_for_history: '等待符合条件的开奖缓存',
          missed_cutoff: '错过截止，禁止补发', unconfigured: '未配置', disabled: '已停用'}[n] || n || '—';
      },
      strategyName(n) {
        if (n === 'opt_jackpot_balanced_11' || n === 'preset:jackpot_balanced_11') return '选十头奖目标 · 11种均衡单式';
        const cov = n.match(/^coverage:(preserve|expand):(\d+)$/);
        if (cov) return cov[2] + '注 · ' + (cov[1] === 'preserve' ? '保留原覆盖减注' : '保留原号再扩展');
        const pool = n.match(/^(?:efficiency:)?pool:(model|uniform):(\d+)$/);
        if (pool) return pool[2] + '球围选 · ' + (pool[1] === 'model' ? '模型排名实验' : '均匀对照');
        const wheel = n.match(/^efficiency:wheel4:(model|uniform)$/);
        if (wheel) return '3注轮转选四 · ' + (wheel[1] === 'model' ? '模型排名实验' : '均匀集中对照');
        if (n === 'original:fusion_adaptive') return '原融合票组';
        if (n === 'efficiency:compact') return '同覆盖最少注重组';
        const small = n.match(/^efficiency:small_prize:(\d+)$/);
        if (small) return small[1] + '注不重叠选四 · 少注见小奖';
        const single = n.match(/^pick(\d+)_single_(\d+)$/);
        if (single) return '选' + single[1] + ' · ' + single[2] + '注单式';
        const eff = n.match(/^efficiency:(model|uniform):(\d+)$/);
        if (eff) return eff[2] + '注 · ' + (eff[1] === 'model' ? '融合排名分散' : '均匀分散对照');
        if (n.startsWith('opt_')) return this.strategyName('preset:' + n.slice(4));
        const comp = n.match(/^pick(\d+)_compound_(\d+)$/);
        if (comp) return '选' + comp[1] + ' · ' + comp[2] + '码复式';
        if (n.startsWith('single:')) return '单模型 · ' + this.expertName(n.slice(7));
        if (n.startsWith('without:')) return '移除 · ' + this.expertName(n.slice(8));
        if (n.startsWith('rescue:')) return '救援 · ' + this.expertName(n.slice(7));
        return presets[n] || n;
      },
      crossRuleName(n) {
        const [method, arg, last] = n.split(':');
        const labels = {fusion: '原融合', uniform: '同大小均匀', experts_frequency: '7单模型频次',
          experts_fusion_tie: '7单模型频次＋融合破同频', fusion_family_frequency: '3融合频次',
          all_schemes_frequency: '全部方案频次', distinct_schemes_frequency: '内容去重后频次', stratified: '排名分层',
          causal_selector: '只用此前标签选规则', experts: '7单模型', fusion_family: '3融合', all_schemes: '全部来源池',
          distinct_schemes: '去重内容池'};
        return (labels[method] || method) + (arg === 'threshold' ? (last === '1' ? ' · 严格交集' : last === '0' ? ' · 并集' :
          ' · 至少' + Number(last) * 100 + '%池') : ' · ' + arg + '号');
      },
      save(blob, name) {
        const u = URL.createObjectURL(blob), a = document.createElement('a');
        a.href = u; a.download = name; a.click();
        setTimeout(() => URL.revokeObjectURL(u), 1000);
      },
      saveJSON(value, name) { this.save(new Blob([JSON.stringify(value, null, 2)], {type: 'application/json'}), name); },
    },
  };
  root.ReviewCommonMixin.formatProbability = formatProbability;
})(typeof window !== 'undefined' ? window : globalThis);
