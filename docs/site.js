/* ============================================================
   Spotter AI — freight-rate take-home explainer.
   All data comes from window.DATA (docs/data.js).
   Charts are hand-built inline SVG. No libraries, no network.
   ============================================================ */
(function () {
  'use strict';

  var DATA = window.DATA;

  /* ---------------- tiny helpers ---------------- */

  function $(id) { return document.getElementById(id); }
  var SVGNS = 'http://www.w3.org/2000/svg';

  function svgEl(tag, attrs, parent) {
    var el = document.createElementNS(SVGNS, tag);
    if (attrs) for (var k in attrs) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  }

  function txt(parent, x, y, s, cls, anchor, fill) {
    var t = svgEl('text', { x: x, y: y, 'class': cls || 'ax', 'text-anchor': anchor || 'start' }, parent);
    if (fill) t.setAttribute('fill', fill);
    t.textContent = s;
    return t;
  }

  function money(v, d) { return (v < 0 ? '−' : '') + '$' + Math.abs(v).toFixed(d == null ? 2 : d); }
  function signedMoney(v) { return (v >= 0 ? '+$' : '−$') + Math.abs(v).toFixed(2); }
  function pct(v, d) { return v.toFixed(d == null ? 2 : d) + '%'; }
  function signedPctInt(v) { return (v >= 0 ? '+' : '−') + Math.abs(Math.round(v)) + '%'; }
  function signedPct2(v) { return (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2) + '%'; }
  function rfmt(v, d) { return (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d == null ? 2 : d); }
  function int(v) { return Math.round(v).toLocaleString('en-US'); }

  function scaleLinear(d0, d1, r0, r1) {
    var f = function (v) { return r0 + ((v - d0) / (d1 - d0)) * (r1 - r0); };
    f.invert = function (p) { return d0 + ((p - r0) / (r1 - r0)) * (d1 - d0); };
    return f;
  }

  function niceStep(range, n) {
    var raw = range / n;
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var norm = raw / mag;
    return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  }

  function ticksFor(min, max, n) {
    var step = niceStep(max - min, n);
    var first = Math.ceil(min / step - 1e-9) * step;
    var out = [];
    for (var v = first; v <= max + 1e-9; v += step) out.push(Number(v.toPrecision(12)));
    return out;
  }

  function mean(a) { return a.reduce(function (s, v) { return s + v; }, 0) / a.length; }

  /* 7-day centered rolling mean; centers with null are null; nulls in window are skipped */
  function rollingMean(values, half) {
    return values.map(function (v, i) {
      if (v == null) return null;
      var s = 0, n = 0;
      for (var j = Math.max(0, i - half); j <= Math.min(values.length - 1, i + half); j++) {
        if (values[j] != null) { s += values[j]; n++; }
      }
      return s / n;
    });
  }

  function linePath(vals, x, y) {
    var d = '', pen = false;
    vals.forEach(function (v, i) {
      if (v == null) { pen = false; return; }
      d += (pen ? 'L' : 'M') + x(i).toFixed(2) + ' ' + y(v).toFixed(2) + ' ';
      pen = true;
    });
    return d.trim();
  }

  function bandPath(lo, hi, x, y) {
    var d = '';
    lo.forEach(function (v, i) { d += (i ? 'L' : 'M') + x(i).toFixed(2) + ' ' + y(v).toFixed(2) + ' '; });
    for (var i = hi.length - 1; i >= 0; i--) d += 'L' + x(i).toFixed(2) + ' ' + y(hi[i]).toFixed(2) + ' ';
    return d + 'Z';
  }

  var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  var WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

  function weekdayOf(dateStr) {
    var p = dateStr.split('-');
    return WEEKDAYS[new Date(Date.UTC(+p[0], +p[1] - 1, +p[2])).getUTCDay()];
  }
  function prettyDate(dateStr) {
    var p = dateStr.split('-');
    return MONTHS[+p[1] - 1] + ' ' + (+p[2]) + ', ' + p[0];
  }

  /* ---------------- tooltip ---------------- */

  var tip = (function () {
    var el = $('tip');
    return {
      show: function (html, ev) { el.innerHTML = html; el.classList.add('on'); this.move(ev); },
      move: function (ev) {
        var pad = 14;
        var x = ev.clientX + pad, y = ev.clientY + pad;
        var w = el.offsetWidth, h = el.offsetHeight;
        if (x + w > window.innerWidth - 10) x = ev.clientX - w - pad;
        if (y + h > window.innerHeight - 10) y = ev.clientY - h - pad;
        el.style.left = Math.max(8, x) + 'px';
        el.style.top = Math.max(8, y) + 'px';
      },
      hide: function () { el.classList.remove('on'); }
    };
  })();

  function tt(title, rows, note) {
    var h = '<div class="tt-t">' + title + '</div>';
    rows.forEach(function (r) { h += '<div class="tt-r"><span>' + r[0] + '</span><b>' + r[1] + '</b></div>'; });
    if (note) h += '<div class="tt-note">' + note + '</div>';
    return h;
  }

  function bindTip(target, htmlFn) {
    target.addEventListener('mouseenter', function (e) { tip.show(htmlFn(e), e); });
    target.addEventListener('mousemove', tip.move);
    target.addEventListener('mouseleave', tip.hide);
  }

  /* ---------------- chart scaffolding ---------------- */

  function mountFrame(container, w, h) {
    container.innerHTML = '';
    var svg = svgEl('svg', { viewBox: '0 0 ' + w + ' ' + h, 'class': 'chart', 'aria-hidden': 'true' });
    container.appendChild(svg);
    return svg;
  }

  /* cls: bar-v | bar-v-neg | bar-h | line-draw | fade-in | band | dot */
  function anim(el, cls, animate, delay) {
    el.classList.add(cls);
    if (!animate) el.classList.add('shown');
    else if (delay) el.style.transitionDelay = delay + 'ms';
    return el;
  }

  function legendHTML(items) {
    return items.map(function (it) {
      return '<span class="li"><span class="' + it[0] + '" style="' + it[1] + '"></span>' + it[2] + '</span>';
    }).join('');
  }

  /* ================= section 2: timeline ================= */

  function buildTimeline(animate) {
    var svg = mountFrame($('timelineChart'), 520, 118);
    var M = { l: 10, r: 10, t: 30, b: 44 };
    var pw = 520 - M.l - M.r;
    var slot = pw / 12;
    var segW = slot - 5;

    txt(svg, M.l + slot * 5, M.t - 12, 'labelled (Jan–Oct)', 'ax-title', 'middle', '#2A8C99');
    txt(svg, M.l + slot * 11, M.t - 12, 'to predict', 'ax-title', 'middle', '#E4572E');

    MONTHS.forEach(function (m, i) {
      var labelled = i < 10;
      var x0 = M.l + i * slot + 2.5;
      var rect = svgEl('rect', {
        x: x0, y: M.t, width: segW, height: 26, rx: 6,
        fill: labelled ? '#8FC9C9' : '#E4572E'
      }, svg);
      anim(rect, 'bar-h', animate, i * 35);
      txt(svg, x0 + segW / 2, M.t + 46, m, 'ax', 'middle');
      bindTip(rect, function () {
        return tt(m + ' 2025', [['status', labelled ? 'labelled — in train_test.csv' : 'to predict — in validation.csv']]);
      });
    });
    svgEl('line', { x1: M.l, x2: 510, y1: M.t + 34, y2: M.t + 34, 'class': 'axis-line' }, svg);
  }

  /* ================= section 3: quote_signal bars ================= */

  var QUOTE_COLORS = { direct: '#2A8C99', inverted: '#F2A541', pure: '#E4572E', unlabelled: '#E4572E' };
  var QUOTE_REGIME = { direct: 'direct copy', inverted: 'sign-flipped copy', pure: 'pure noise', unlabelled: 'unlabelled (Nov–Dec)' };

  function buildQuote(mode, animate) {
    var svg = mountFrame($('quoteChart'), 600, 372);
    var M = { l: 50, r: 16, t: 24, b: 46 };
    var pw = 600 - M.l - M.r, ph = 372 - M.t - M.b;
    var y = scaleLinear(-1.05, 1.05, M.t + ph, M.t);
    var slot = pw / 12, bw = slot * 0.62;
    var x = function (i) { return M.l + slot * (i + 0.5); };

    txt(svg, 8, M.t - 8, 'correlation (r)', 'ax-title', 'start');
    [-1, -0.5, 0, 0.5, 1].forEach(function (v) {
      var yy = y(v);
      svgEl('line', { x1: M.l, x2: 600 - M.r, y1: yy, y2: yy, 'class': v === 0 ? 'zero-line' : 'gridline' }, svg);
      txt(svg, M.l - 10, yy + 4, rfmt(v), 'ax', 'end');
    });

    var corr = mode === 'rpm' ? DATA.quote_signal.corr_rpm : DATA.quote_signal.corr_dist;
    var metricName = mode === 'rpm' ? 'vs rate per mile' : 'vs distance';

    DATA.quote_signal.months.forEach(function (m, i) {
      var v = corr[i];
      var regime = DATA.quote_signal.regime[i];
      var cx = x(i);
      txt(svg, cx, 372 - 22, m, 'ax', 'middle');
      if (v == null) {
        var rect = svgEl('rect', { x: cx - bw / 2, y: M.t, width: bw, height: ph, rx: 4, 'class': 'nolabel-box' }, svg);
        anim(rect, 'fade-in', animate, i * 30);
        txt(svg, cx, y(0) - 8, 'no labels', 'nolabel-t', 'middle');
        bindTip(rect, function () {
          return tt(m, [[metricName, 'no labels'], ['regime', QUOTE_REGIME[regime]]]);
        });
        return;
      }
      var y0 = y(0), y1 = y(v);
      var h = Math.max(Math.abs(y1 - y0), 1.5);
      var bar = svgEl('rect', {
        x: cx - bw / 2, y: Math.min(y0, y1), width: bw, height: h, rx: 2.5,
        fill: QUOTE_COLORS[regime]
      }, svg);
      anim(bar, v >= 0 ? 'bar-v' : 'bar-v-neg', animate, i * 30);
      bindTip(bar, function () {
        return tt(m, [[metricName, 'r = ' + rfmt(v)], ['regime', QUOTE_REGIME[regime]]]);
      });
    });
  }

  /* ================= section 4: daily dual-axis line ================= */

  function buildDaily(animate) {
    var D = DATA.daily;
    var n = D.dates.length;
    var W = 1000, H = 340;
    var svg = mountFrame($('dailyChart'), W, H);
    var M = { l: 48, t: 26, r: 60, b: 40 };
    var pw = W - M.l - M.r, ph = H - M.t - M.b;
    var x = scaleLinear(0, n - 1, M.l, W - M.r);
    var yMi = scaleLinear(0.75, 1.45, M.t + ph, M.t);
    var yRate = scaleLinear(-5.9, 5.9, M.t + ph, M.t);
    var roll = rollingMean(D.rate_level_pct, 3);

    [0.8, 1.0, 1.2, 1.4].forEach(function (v) {
      var yy = yMi(v);
      svgEl('line', { x1: M.l, x2: W - M.r, y1: yy, y2: yy, 'class': 'gridline' }, svg);
      txt(svg, M.l - 10, yy + 4, v.toFixed(1), 'ax', 'end');
    });
    [-4, -2, 0, 2, 4].forEach(function (v) {
      txt(svg, W - M.r + 10, yRate(v) + 4, (v > 0 ? '+' + v : String(v)) + '%', 'ax', 'start');
    });

    var monthStarts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    monthStarts.forEach(function (idx, m) {
      var xx = x(idx);
      svgEl('line', { x1: xx, x2: xx, y1: M.t, y2: M.t + ph, 'class': 'gridline', opacity: 0.55 }, svg);
      txt(svg, xx + 7, H - 14, MONTHS[m], 'ax', 'start');
    });

    var novIdx = D.dates.indexOf('2025-11-01');
    var shadeX = x(novIdx - 0.5);
    svgEl('rect', { x: shadeX, y: M.t, width: W - M.r - shadeX, height: ph, 'class': 'shade' }, svg);
    txt(svg, (shadeX + W - M.r) / 2, M.t + 15, 'to predict', 'shade-label', 'middle');

    txt(svg, 8, M.t - 10, 'market_index', 'ax-title', 'start', '#C98A1E');
    txt(svg, W - 8, M.t - 10, 'rate level % (7-day mean)', 'ax-title', 'end', '#2A8C99');

    anim(svgEl('path', {
      d: linePath(D.market_index, x, yMi), fill: 'none', stroke: '#F2A541',
      'stroke-width': 2, pathLength: 1, 'class': 'line-draw'
    }, svg), 'line-draw', animate);

    anim(svgEl('path', {
      d: linePath(roll, x, yRate), fill: 'none', stroke: '#2A8C99',
      'stroke-width': 2.6, pathLength: 1, 'class': 'line-draw'
    }, svg), 'line-draw', animate, 150);

    /* same-day shock markers */
    ['2025-04-16', '2025-07-25', '2025-10-03'].forEach(function (ds) {
      var i = D.dates.indexOf(ds);
      if (i < 0) return;
      var c = svgEl('circle', {
        cx: x(i), cy: yMi(D.market_index[i]), r: 4, fill: '#E4572E',
        stroke: '#fff', 'stroke-width': 1.5, 'class': 'fade-in'
      }, svg);
      anim(c, 'fade-in', animate, 650);
      bindTip(c, function () {
        return tt(prettyDate(ds) + ' — same-day shock', [
          ['market_index', D.market_index[i].toFixed(2)],
          ['rate level', D.rate_level_pct[i] == null ? '—' : signedPct2(D.rate_level_pct[i])]
        ]);
      });
    });

    /* crosshair */
    var cross = svgEl('g', { 'class': 'cross', style: 'display:none' }, svg);
    var cline = svgEl('line', { y1: M.t, y2: M.t + ph }, cross);
    var cMi = svgEl('circle', { r: 3.5, fill: '#F2A541', stroke: '#fff', 'stroke-width': 1.5 }, cross);
    var cRate = svgEl('circle', { r: 3.5, fill: '#2A8C99', stroke: '#fff', 'stroke-width': 1.5 }, cross);
    var overlay = svgEl('rect', { x: M.l, y: M.t, width: pw, height: ph, fill: 'transparent', 'pointer-events': 'all' }, svg);

    overlay.addEventListener('mousemove', function (e) {
      var rect = svg.getBoundingClientRect();
      var px = ((e.clientX - rect.left) / rect.width) * W;
      var i = Math.max(0, Math.min(n - 1, Math.round(x.invert(px))));
      var xi = x(i);
      cross.style.display = '';
      cline.setAttribute('x1', xi); cline.setAttribute('x2', xi);
      cMi.setAttribute('cx', xi); cMi.setAttribute('cy', yMi(D.market_index[i]));
      var rv = D.rate_level_pct[i];
      cRate.setAttribute('cx', xi);
      if (rv != null) { cRate.style.display = ''; cRate.setAttribute('cy', yRate(rv)); }
      else cRate.style.display = 'none';
      tip.show(tt(prettyDate(D.dates[i]), [
        ['market_index', D.market_index[i].toFixed(2)],
        ['rate level', rv == null ? '— no labels' : signedPct2(rv)],
        ['7-day mean', roll[i] == null ? '—' : signedPct2(roll[i])]
      ]), e);
    });
    overlay.addEventListener('mouseleave', function () { cross.style.display = 'none'; tip.hide(); });
  }

  /* ================= section 6: split diagram ================= */

  var splitLocked = null;

  function buildSplit(animate) {
    var svg = mountFrame($('splitChart'), 640, 248);
    var M = { l: 68, t: 30, r: 14, b: 12 };
    var rowH = 42, cellH = 22, gap = 3;
    var pw = 640 - M.l - M.r;
    var cellW = (pw - 11 * gap) / 12;
    var cellX = function (i) { return M.l + i * (cellW + gap); };
    var foldsMAE = DATA.folds.stage3_static;
    var finalRow = null;
    DATA.ladder.forEach(function (d) { if (d.key === 'stage3_static_optimal_ensemble') finalRow = d; });

    MONTHS.forEach(function (m, i) { txt(svg, cellX(i) + cellW / 2, M.t - 10, m, 'ax', 'middle'); });

    var specs = [
      { label: 'Fold 1', trainTo: 5, test: 6 },
      { label: 'Fold 2', trainTo: 6, test: 7 },
      { label: 'Fold 3', trainTo: 7, test: 8 },
      { label: 'Fold 4', trainTo: 8, test: 9 },
      { label: 'Final', trainTo: 9, test: -1, predict: true }
    ];

    var rowsEls = [];

    function setSplitActive(r) {
      rowsEls.forEach(function (g, i) {
        g.style.opacity = (r == null || i === r) ? 1 : 0.3;
      });
      var out = $('foldReadout');
      if (r == null) {
        out.textContent = "Hover or click a row to see that fold's out-of-time MAE.";
        return;
      }
      if (r < 4) {
        out.textContent = specs[r].label + ' · train Jan–' + MONTHS[5 + r] + ' → test ' + MONTHS[6 + r] +
          ' · final blend MAE ' + money(foldsMAE[r]);
      } else {
        out.textContent = 'Final · train Jan–Oct → predict Nov–Dec · clean MAE ' +
          money(finalRow.clean_mae) + ' (' + pct(finalRow.clean_mape) + ')';
      }
    }

    specs.forEach(function (spec, r) {
      var g = svgEl('g', { 'class': 'fold-row' }, svg);
      rowsEls.push(g);
      var top = M.t + r * rowH;
      txt(g, M.l - 12, top + cellH / 2 + 4, spec.label, 'row-label', 'end');
      MONTHS.forEach(function (m, i) {
        var fill = null, role = 'not used in this fold';
        if (i <= spec.trainTo) { fill = '#8FC9C9'; role = 'train'; }
        else if (i === spec.test) { fill = '#2A8C99'; role = 'test month'; }
        else if (spec.predict) { fill = '#E4572E'; role = 'to predict'; }
        var attrs = { x: cellX(i), y: top, width: cellW, height: cellH, rx: 4 };
        if (fill) attrs.fill = fill; else attrs['class'] = 'cell-empty';
        var rect = svgEl('rect', attrs, g);
        anim(rect, 'fade-in', animate, r * 50 + i * 12);
        bindTip(rect, function () { return tt(spec.label + ' · ' + m, [['role', role]]); });
      });
      g.addEventListener('mouseenter', function () { setSplitActive(r); });
      g.addEventListener('mousemove', function () { setSplitActive(r); });
      g.addEventListener('mouseleave', function () { setSplitActive(splitLocked); });
      g.addEventListener('click', function () {
        splitLocked = (splitLocked === r) ? null : r;
        setSplitActive(splitLocked == null ? null : r);
      });
    });
  }

  /* ================= section 8: comparison ladder ================= */

  var GROUPS = {
    stock: { label: 'Stock', color: '#E4572E' },
    scratch: { label: 'From scratch', color: '#2A8C99' },
    post: { label: 'Pretrained', color: '#3E7CB1' },
    ens: { label: 'Ensembling / RL', color: '#5B6B70' },
    final: { label: 'Final', color: '#064A56' }
  };
  var ladderMetric = 'clean';
  var ladderFilter = null;

  function buildLadder(animate) {
    var rows = DATA.ladder;
    var key = ladderMetric === 'mape' ? 'clean_mape' : (ladderMetric === 'all' ? 'all_mae' : 'clean_mae');
    var isPct = ladderMetric === 'mape';
    var max = Math.max.apply(null, rows.map(function (d) { return d[key]; })) * 1.06;
    var rowH = 25;
    var W = 1000, M = { l: 296, t: 12, r: 96, b: 54 };
    var H = M.t + rows.length * rowH + M.b;
    var svg = mountFrame($('ladderChart'), W, H);
    var x = scaleLinear(0, max, M.l, W - M.r);

    rows.forEach(function (d, i) {
      var g = svgEl('g', { 'class': 'lrow' }, svg);
      if (ladderFilter && d.group !== ladderFilter) g.style.opacity = 0.16;
      var yc = M.t + i * rowH + rowH / 2;
      txt(g, M.l - 14, yc + 4.5, d.label, 'lrow-label', 'end');
      var bar = svgEl('rect', {
        x: M.l, y: yc - 7.5, width: Math.max(x(d[key]) - M.l, 2), height: 15, rx: 4,
        fill: GROUPS[d.group].color
      }, g);
      anim(bar, 'bar-h', animate, i * 26);
      txt(g, Math.min(x(d[key]) + 10, W - M.r - 4), yc + 4.5,
        isPct ? pct(d[key]) : money(d[key]), 'lrow-val', 'start', GROUPS[d.group].color);
      bindTip(bar, function () {
        return tt(d.label, [
          ['clean MAE', money(d.clean_mae)],
          ['all-rows MAE', money(d.all_mae)],
          ['MAPE (clean)', pct(d.clean_mape)]
        ], GROUPS[d.group].label + ' run');
      });
    });

    var axY = M.t + rows.length * rowH + 8;
    svgEl('line', { x1: M.l, x2: W - M.r, y1: axY, y2: axY, 'class': 'axis-line' }, svg);
    ticksFor(0, max, 5).forEach(function (v) {
      var xx = x(v);
      svgEl('line', { x1: xx, x2: xx, y1: axY, y2: axY + 5, 'class': 'tick-line' }, svg);
      txt(svg, xx, axY + 20, isPct ? v + '%' : String(v), 'ax', 'middle');
    });
    txt(svg, M.l, axY + 38, isPct ? 'clean rows · MAPE (% of rate)'
      : (ladderMetric === 'all' ? 'all rows · MAE ($ per load)' : 'clean rows · MAE ($ per load)'), 'ax-title', 'start');
  }

  function buildLadderLegend() {
    var el = $('ladderLegend');
    el.innerHTML = '';
    Object.keys(GROUPS).forEach(function (k) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'lg-chip' + (ladderFilter === k ? ' on' : '');
      b.innerHTML = '<span class="sw" style="background:' + GROUPS[k].color + '"></span>' + GROUPS[k].label;
      b.addEventListener('click', function () {
        ladderFilter = (ladderFilter === k) ? null : k;
        buildLadderLegend();
        document.querySelectorAll('#ladderChart .lrow').forEach(function (g, i) {
          g.style.opacity = (ladderFilter && DATA.ladder[i].group !== ladderFilter) ? 0.16 : 1;
        });
        b.blur();
      });
      el.appendChild(b);
    });
  }

  /* ================= section 9a: per-fold lines ================= */

  var FSERIES = [
    { key: 'stage0_naive_all_raw', color: '#E4572E', dashed: true, label: 'Stock LGBM, all raw' },
    { key: 'stage0_naive_raw_mi', color: '#F2A541', dashed: true, label: 'Stock LGBM, no quote_signal' },
    { key: 'stage1_xgboost', color: '#2A8C99', label: 'XGBoost (from scratch)' },
    { key: 'stage2_tabicl_sft', color: '#3E7CB1', label: 'TabICLv2 + adapter' },
    { key: 'stage3_static', color: '#064A56', width: 3, label: 'Final blend' }
  ];

  function buildFolds(animate) {
    var F = DATA.folds;
    var W = 520, H = 330;
    var svg = mountFrame($('foldsChart'), W, H);
    var M = { l: 52, t: 20, r: 16, b: 44 };
    var pw = W - M.l - M.r, ph = H - M.t - M.b;
    var x = function (i) { return M.l + (pw * (i + 0.5)) / 4; };
    var y = scaleLinear(0, 125, M.t + ph, M.t);

    [0, 25, 50, 75, 100, 125].forEach(function (v) {
      var yy = y(v);
      svgEl('line', { x1: M.l, x2: W - M.r, y1: yy, y2: yy, 'class': v === 0 ? 'axis-line' : 'gridline' }, svg);
      txt(svg, M.l - 10, yy + 4, String(v), 'ax', 'end');
    });
    txt(svg, 8, M.t - 4, 'MAE ($ per load)', 'ax-title', 'start');
    F.folds.forEach(function (m, i) { txt(svg, x(i), M.t + ph + 22, m, 'ax', 'middle'); });

    FSERIES.forEach(function (s, si) {
      var vals = F[s.key];
      var d = vals.map(function (v, i) { return (i ? 'L' : 'M') + x(i).toFixed(2) + ' ' + y(v).toFixed(2); }).join(' ');
      var attrs = { d: d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2.2 };
      if (s.dashed) { attrs['stroke-dasharray'] = '5 4'; attrs['class'] = 'fade-in'; }
      else { attrs.pathLength = 1; attrs['class'] = 'line-draw'; }
      anim(svgEl('path', attrs, svg), s.dashed ? 'fade-in' : 'line-draw', animate, si * 90);
      vals.forEach(function (v, i) {
        var c = svgEl('circle', {
          cx: x(i), cy: y(v), r: 3.2, fill: s.color, stroke: '#fff', 'stroke-width': 1.3, 'class': 'dot'
        }, svg);
        anim(c, 'dot', animate, 400 + si * 90 + i * 25);
        bindTip(c, function () { return tt(s.label + ' · ' + F.folds[i], [['MAE', money(v)]]); });
      });
    });
  }

  /* ================= section 9b: unseen-city bars ================= */

  function buildCities(animate) {
    var C = DATA.cities;
    var W = 520, H = 330;
    var svg = mountFrame($('citiesChart'), W, H);
    var M = { l: 188, t: 18, r: 64, b: 46 };
    var pw = W - M.l - M.r, ph = H - M.t - M.b;
    var rowsN = C.labels.length;
    var rowH = ph / rowsN;
    var x = scaleLinear(0, 52, M.l, M.l + pw);
    var colors = ['#E4572E', '#3E7CB1', '#2A8C99', '#3E7CB1', '#2A8C99', '#064A56'];
    var notes = {
      0: 'city IDs memorise the seen lanes — this fails on new cities',
      5: 'the final blend with coordinate features generalises'
    };

    [0, 10, 20, 30, 40, 50].forEach(function (v) {
      svgEl('line', { x1: x(v), x2: x(v), y1: M.t, y2: M.t + ph, 'class': v === 0 ? 'axis-line' : 'gridline' }, svg);
      txt(svg, x(v), M.t + ph + 20, String(v), 'ax', 'middle');
    });
    txt(svg, M.l, M.t + ph + 38, 'MAE ($ per load)', 'ax-title', 'start');

    C.labels.forEach(function (label, i) {
      var yc = M.t + i * rowH + rowH / 2;
      var v = C.mae[i];
      txt(svg, M.l - 12, yc + 4, label, 'lrow-label', 'end');
      var bar = svgEl('rect', {
        x: x(0), y: yc - 9, width: Math.max(x(v) - x(0), 2), height: 18, rx: 4, fill: colors[i]
      }, svg);
      anim(bar, 'bar-h', animate, i * 45);
      txt(svg, x(v) + 8, yc + 4, money(v), 'lrow-val', 'start', colors[i]);
      bindTip(bar, function () { return tt(label, [['MAE', money(v)]], notes[i]); });
    });
  }

  /* ================= section 10: error by distance ================= */

  function buildDistance(animate) {
    var E = DATA.error;
    var W = 720, H = 350;
    var svg = mountFrame($('distanceChart'), W, H);
    var M = { l: 54, t: 24, r: 56, b: 48 };
    var pw = W - M.l - M.r, ph = H - M.t - M.b;
    var slot = pw / 6;
    var xc = function (i) { return M.l + slot * (i + 0.5); };
    var yL = scaleLinear(0, 74, M.t + ph, M.t);
    var yR = scaleLinear(0, 3.3, M.t + ph, M.t);

    [0, 10, 20, 30, 40, 50, 60, 70].forEach(function (v) {
      var yy = yL(v);
      svgEl('line', { x1: M.l, x2: W - M.r, y1: yy, y2: yy, 'class': v === 0 ? 'axis-line' : 'gridline' }, svg);
      txt(svg, M.l - 10, yy + 4, String(v), 'ax', 'end');
    });
    [0, 1, 2, 3].forEach(function (v) {
      txt(svg, W - M.r + 10, yR(v) + 4, v + '%', 'ax', 'start', '#E4572E');
    });
    txt(svg, 8, M.t - 8, 'MAE ($ per load)', 'ax-title', 'start');
    txt(svg, W - 8, M.t - 8, 'MAPE (%)', 'ax-title', 'end', '#C8502C');
    txt(svg, M.l, H - 10, 'trip distance (miles)', 'ax-title', 'start');

    E.distance_labels.forEach(function (label, i) {
      txt(svg, xc(i), M.t + ph + 22, label, 'ax', 'middle');
      var v = E.distance_mae[i];
      var bar = svgEl('rect', {
        x: xc(i) - slot * 0.3, y: yL(v), width: slot * 0.6, height: M.t + ph - yL(v), rx: 3, fill: '#2A8C99'
      }, svg);
      anim(bar, 'bar-v', animate, i * 45);
      bindTip(bar, function () {
        return tt(label + ' mi', [['MAE', money(v)], ['MAPE', pct(E.distance_mape[i])]]);
      });
    });

    var pts = E.distance_mape.map(function (v, i) {
      return (i ? 'L' : 'M') + xc(i).toFixed(2) + ' ' + yR(v).toFixed(2);
    }).join(' ');
    anim(svgEl('path', {
      d: pts, fill: 'none', stroke: '#E4572E', 'stroke-width': 2.4, pathLength: 1, 'class': 'line-draw'
    }, svg), 'line-draw', animate, 250);

    E.distance_mape.forEach(function (v, i) {
      var c = svgEl('circle', {
        cx: xc(i), cy: yR(v), r: 3.4, fill: '#E4572E', stroke: '#fff', 'stroke-width': 1.4, 'class': 'dot'
      }, svg);
      anim(c, 'dot', animate, 600 + i * 40);
      bindTip(c, function () {
        return tt(E.distance_labels[i] + ' mi', [['MAE', money(E.distance_mae[i])], ['MAPE', pct(v)]]);
      });
    });
  }

  /* ================= section 11: december chart ================= */

  function decLegendHTML(showMI) {
    var items = [
      ['sw sw-line', 'background:#064A56', 'prediction'],
      ['sw', 'background:rgba(6,74,86,0.16)', '80% band'],
      ['sw', 'background:rgba(6,74,86,0.10)', '90% band']
    ];
    if (showMI) items.push(['sw sw-line-dash', 'border-color:#F2A541', 'market_index (right axis)']);
    return legendHTML(items);
  }

  function buildDecember(showMI, animate) {
    var Dc = DATA.december;
    var n = Dc.dates.length;
    var W = 1040, H = 300;
    var svg = mountFrame($('decChart'), W, H);
    var M = { l: 56, t: 26, r: 60, b: 44 };
    var pw = W - M.l - M.r, ph = H - M.t - M.b;
    var x = scaleLinear(-0.5, n - 0.5, M.l, W - M.r);
    var yL = scaleLinear(798, 912, M.t + ph, M.t);
    var yR = scaleLinear(0.8, 1.06, M.t + ph, M.t);

    [800, 825, 850, 875, 900].forEach(function (v) {
      var yy = yL(v);
      svgEl('line', { x1: M.l, x2: W - M.r, y1: yy, y2: yy, 'class': 'gridline' }, svg);
      txt(svg, M.l - 10, yy + 4, String(v), 'ax', 'end');
    });
    svgEl('line', { x1: M.l, x2: W - M.r, y1: M.t + ph, y2: M.t + ph, 'class': 'axis-line' }, svg);
    [0, 7, 14, 21, 28].forEach(function (i) {
      txt(svg, x(i), M.t + ph + 22, 'Dec ' + (i + 1), 'ax', 'middle');
    });
    txt(svg, 8, M.t - 10, 'predicted rate ($ per load)', 'ax-title', 'start');

    if (showMI) {
      [0.8, 0.9, 1.0].forEach(function (v) {
        txt(svg, W - M.r + 10, yR(v) + 4, v.toFixed(2), 'ax', 'start');
      });
      txt(svg, W - 8, M.t - 10, 'market_index', 'ax-title', 'end', '#C98A1E');
      var dMi = Dc.market_index.map(function (v, i) {
        return (i ? 'L' : 'M') + x(i).toFixed(2) + ' ' + yR(v).toFixed(2);
      }).join(' ');
      anim(svgEl('path', {
        d: dMi, fill: 'none', stroke: '#F2A541', 'stroke-width': 2, 'stroke-dasharray': '5 4', 'class': 'fade-in'
      }, svg), 'fade-in', animate);
    }

    anim(svgEl('path', {
      d: bandPath(Dc.lo90, Dc.hi90, x, yL), fill: '#064A56', 'fill-opacity': 0.10, stroke: 'none', 'class': 'band'
    }, svg), 'band', animate);
    anim(svgEl('path', {
      d: bandPath(Dc.lo80, Dc.hi80, x, yL), fill: '#064A56', 'fill-opacity': 0.16, stroke: 'none', 'class': 'band'
    }, svg), 'band', animate, 120);

    var dPred = Dc.pred.map(function (v, i) {
      return (i ? 'L' : 'M') + x(i).toFixed(2) + ' ' + yL(v).toFixed(2);
    }).join(' ');
    anim(svgEl('path', {
      d: dPred, fill: 'none', stroke: '#064A56', 'stroke-width': 2.6, pathLength: 1, 'class': 'line-draw'
    }, svg), 'line-draw', animate, 200);

    Dc.pred.forEach(function (v, i) {
      var c = svgEl('circle', { cx: x(i), cy: yL(v), r: 2.3, fill: '#064A56', 'class': 'dot' }, svg);
      anim(c, 'dot', animate, 500 + i * 12);
    });

    var cross = svgEl('g', { 'class': 'cross', style: 'display:none' }, svg);
    var cline = svgEl('line', { y1: M.t, y2: M.t + ph }, cross);
    var cDot = svgEl('circle', { r: 4, fill: '#064A56', stroke: '#fff', 'stroke-width': 1.5 }, cross);
    var overlay = svgEl('rect', { x: M.l, y: M.t, width: pw, height: ph, fill: 'transparent', 'pointer-events': 'all' }, svg);

    overlay.addEventListener('mousemove', function (e) {
      var rect = svg.getBoundingClientRect();
      var px = ((e.clientX - rect.left) / rect.width) * W;
      var i = Math.max(0, Math.min(n - 1, Math.round(x.invert(px))));
      var xi = x(i);
      cross.style.display = '';
      cline.setAttribute('x1', xi); cline.setAttribute('x2', xi);
      cDot.setAttribute('cx', xi); cDot.setAttribute('cy', yL(Dc.pred[i]));
      var rows = [
        ['prediction', money(Dc.pred[i])],
        ['80% range', money(Dc.lo80[i]) + ' – ' + money(Dc.hi80[i])]
      ];
      if (showMI) rows.push(['market_index', Dc.market_index[i].toFixed(2)]);
      tip.show(tt(weekdayOf(Dc.dates[i]) + ' · Dec ' + (i + 1), rows), e);
    });
    overlay.addEventListener('mouseleave', function () { cross.style.display = 'none'; tip.hide(); });
  }

  /* ================= data-driven text ================= */

  function fillTexts() {
    var L = {};
    DATA.ladder.forEach(function (d) { L[d.key] = d; });
    var stock = L.stage0_naive_stock_lgbm_all_raw;
    var final = L.stage3_static_optimal_ensemble;
    var drop = ((final.clean_mae / stock.clean_mae) - 1) * 100;
    var cityId = DATA.cities.mae[0];
    var cityBlend = DATA.cities.mae[DATA.cities.mae.length - 1];
    var cityDrop = ((cityBlend / cityId) - 1) * 100;

    /* hero stat cards */
    var stats = [
      { n: money(stock.clean_mae) + ' <span class="arr">→</span> ' + money(final.clean_mae), l: 'error per load, stock model → final (' + signedPctInt(drop) + ')', slim: true },
      { n: pct(final.clean_mape), l: 'mean absolute % error on future months' },
      { n: signedPctInt(cityDrop), l: 'error on cities never seen in training' },
      { n: int(DATA.data.val_rows), l: 'Nov–Dec 2025 loads predicted' }
    ];
    var heroBox = $('heroStats');
    stats.forEach(function (s) {
      var d = document.createElement('div');
      d.className = 'card stat';
      d.innerHTML = '<div class="n' + (s.slim ? ' slim' : '') + '">' + s.n + '</div><div class="l">' + s.l + '</div>';
      heroBox.appendChild(d);
    });

    $('nTrain').textContent = int(DATA.data.train_rows);
    $('nVal').textContent = int(DATA.data.val_rows);
    $('nDec').textContent = String(DATA.december.dates.length);

    var qs = DATA.quote_signal;
    var directMean = mean(qs.corr_rpm.filter(function (v, i) { return v != null && qs.regime[i] === 'direct'; }));
    var invertedMean = mean(qs.corr_rpm.filter(function (v, i) { return v != null && qs.regime[i] === 'inverted'; }));
    $('rDirect').textContent = rfmt(directMean);
    $('rInverted').textContent = rfmt(invertedMean);

    $('kfMae').textContent = money(DATA.validation.random_kfold_clean_mae);
    $('aucAll').textContent = DATA.validation.adversarial_auc_all.toFixed(2);
    $('aucStatic').textContent = DATA.validation.adversarial_auc_static.toFixed(2);
    $('cityPct').textContent = Math.round(DATA.data.unseen_city_share_val) + '%';

    $('cov80').textContent = (DATA.validation.conformal_cov80 * 100).toFixed(1) + '%';
    $('cov90').textContent = (DATA.validation.conformal_cov90 * 100).toFixed(1) + '%';

    $('finalMae').textContent = money(final.clean_mae);
    $('finalMape').textContent = pct(final.clean_mape);

    /* lane model weight chips */
    var wnames = [
      ['LightGBM', 'lgbm'], ['CatBoost', 'catboost'], ['XGBoost', 'xgboost'],
      ['TabM', 'tabm'], ['TabICLv2 + adapter', 'tabicl_sft']
    ];
    $('laneChips').innerHTML = wnames.map(function (w) {
      return '<span class="wchip">' + w[0] + ' <b>' +
        (DATA.validation.blend_weights[w[1]] * 100).toFixed(1) + '%</b></span>';
    }).join('');

    /* data quality table */
    var Dq = DATA.data, V = DATA.validation;
    var dqRows = [
      { issue: 'Rate outliers', detail: 'over ≈25% off a robust fit; some 3–13×',
        how: int(V.outlier_rows) + ' rows', sub: (V.outlier_fraction * 100).toFixed(1) + '% of loads',
        fix: 'Robust two-pass detector; excluded from training, reported separately' },
      { issue: 'Negative weights', how: int(Dq.neg_weight), fix: 'Sign fixed + flag' },
      { issue: 'Weights capped at 47,500 lb', how: int(Dq.capped_weight), fix: 'Kept + flag' },
      { issue: 'Missing weight / market_index', how: int(Dq.missing_weight) + ' / ' + int(Dq.missing_mi),
        fix: 'Flags; daily-mean fill for market_index' },
      { issue: 'Distance floor at 70 mi', how: '≈110 rows',
        fix: 'Kept: rate genuinely follows the floored distance' },
      { issue: 'Unseen cities', how: '8 cities', sub: Dq.unseen_city_share_val.toFixed(1) + '% of Nov–Dec loads',
        fix: 'Coordinate features instead of city IDs' }
    ];
    $('dqBody').innerHTML = dqRows.map(function (r) {
      return '<tr><td class="issue">' + r.issue +
        (r.detail ? '<span class="detail">' + r.detail + '</span>' : '') +
        '</td><td class="how">' + r.how +
        (r.sub ? '<span class="detail">' + r.sub + '</span>' : '') +
        '</td><td>' + r.fix + '</td></tr>';
    }).join('');

    /* equipment cards */
    var eq = DATA.error.equipment;
    $('equipCards').innerHTML = ['Dry Van', 'Reefer', 'Flatbed'].map(function (k) {
      return '<div class="card eq-card"><div class="name">' + k + '</div><div class="v">' +
        money(eq[k].mae) + '</div><div class="m">MAPE ' + pct(eq[k].mape) + '</div></div>';
    }).join('');

    /* ladder takeaway chips (numbers computed from DATA.ladder) */
    var scratch = L.stage1_scratch_xgboost;
    var drop2 = ((scratch.clean_mae / stock.clean_mae) - 1) * 100;
    var adapterDelta = L.stage2_sft_tabiclv2_adapter.clean_mae - L.stage2_zeroshot_tabiclv2_disentangled.clean_mae;
    var tabpfnDelta = L.tabpfn_ft.clean_mae - L.tabpfn_zero.clean_mae;
    var rlDelta = L.stage3_grpo_rl_router.clean_mae - L.stage3_static_optimal_ensemble.clean_mae;
    $('ladderChips').innerHTML = [
      'Stock → from scratch with clean data: <b>' + signedPctInt(drop2) + '</b>',
      'Fine-tuned adapter on TabICLv2: <b>' + signedMoney(adapterDelta) + '</b> vs zero-shot',
      'Full fine-tune of TabPFN-v2: <b>' + signedMoney(tabpfnDelta) + '</b> (worse)',
      'RL weight router: <b>' + signedMoney(rlDelta) + '</b> vs static blend — no gain, so not shipped'
    ].map(function (t) { return '<span class="chip">' + t + '</span>'; }).join('');

    /* legends */
    $('quoteLegend').innerHTML = legendHTML([
      ['sw', 'background:#2A8C99', 'direct copy'],
      ['sw', 'background:#F2A541', 'sign-flipped'],
      ['sw', 'background:#E4572E', 'pure noise'],
      ['sw sw-dash', '', 'dashed box = no labels']
    ]);
    $('dailyLegend').innerHTML = legendHTML([
      ['sw sw-line', 'background:#F2A541', 'market_index (left axis)'],
      ['sw sw-line', 'background:#2A8C99', 'rate level %, 7-day mean (right axis)'],
      ['sw', 'background:rgba(228,87,46,0.10)', 'to predict']
    ]);
    $('foldsLegend').innerHTML = legendHTML([
      ['sw sw-line-dash', 'border-color:#E4572E', 'Stock LGBM, all raw'],
      ['sw sw-line-dash', 'border-color:#F2A541', 'Stock LGBM, no quote_signal'],
      ['sw sw-line', 'background:#2A8C99', 'XGBoost (from scratch)'],
      ['sw sw-line', 'background:#3E7CB1', 'TabICLv2 + adapter'],
      ['sw sw-line', 'background:#064A56', 'Final blend']
    ]);
    $('distLegend').innerHTML = legendHTML([
      ['sw', 'background:#2A8C99', 'MAE ($)'],
      ['sw sw-line', 'background:#E4572E', 'MAPE (%)']
    ]);
    $('decLegend').innerHTML = decLegendHTML(false);
  }

  /* ================= navigation ================= */

  function initNav() {
    var deck = $('deck');
    var sections = Array.prototype.slice.call(document.querySelectorAll('#deck .slide'));
    var dots = $('dots');
    var current = 0;
    var dotEls = [];

    sections.forEach(function (s, i) {
      var b = document.createElement('button');
      var label = String(i + 1).padStart(2, '0') + ' · ' + s.dataset.name;
      b.type = 'button';
      b.title = label;
      b.setAttribute('aria-label', label);
      b.addEventListener('click', function () { go(i); });
      dots.appendChild(b);
      dotEls.push(b);
    });

    function updateHud() {
      $('hudNum').textContent = String(current + 1).padStart(2, '0');
      $('hudName').textContent = sections[current].dataset.name;
      dotEls.forEach(function (d, i) { d.classList.toggle('on', i === current); });
    }

    function go(i) {
      i = Math.max(0, Math.min(sections.length - 1, i));
      current = i;
      var top = deck.scrollTop + sections[i].getBoundingClientRect().top - deck.getBoundingClientRect().top;
      var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      deck.scrollTo({ top: top, behavior: reduced ? 'auto' : 'smooth' });
      updateHud();
    }

    var NEXT = { ArrowDown: 1, PageDown: 1, ' ': 1, j: 1 };
    var PREV = { ArrowUp: 1, PageUp: 1, k: 1 };

    document.addEventListener('keydown', function (e) {
      var t = e.target;
      var interactive = t && (t.tagName === 'BUTTON' || t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' ||
        t.tagName === 'SELECT' || t.tagName === 'A' || t.isContentEditable);
      if (interactive && (e.key === ' ' || e.key === 'Enter')) return;
      if (NEXT[e.key]) { e.preventDefault(); go(current + 1); }
      else if (PREV[e.key]) { e.preventDefault(); go(current - 1); }
      else if (e.key === 'Home') { e.preventDefault(); go(0); }
      else if (e.key === 'End') { e.preventDefault(); go(sections.length - 1); }
    });

    var ratios = sections.map(function () { return 0; });
    var seen = {};
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        var i = sections.indexOf(en.target);
        ratios[i] = en.intersectionRatio;
        if (en.isIntersecting && !seen[i]) { seen[i] = true; en.target.classList.add('animate'); }
      });
      var best = -1, bi = -1;
      ratios.forEach(function (rv, i) { if (rv > 0 && rv > best) { best = rv; bi = i; } });
      if (bi >= 0) { current = bi; updateHud(); }
    }, { threshold: [0, 0.15, 0.35, 0.6, 0.85] });
    sections.forEach(function (s) { io.observe(s); });

    deck.addEventListener('scroll', function () { tip.hide(); });
    updateHud();
  }

  /* ================= toggles ================= */

  function initToggles() {
    Array.prototype.forEach.call($('quoteSeg').querySelectorAll('button'), function (b) {
      b.addEventListener('click', function () {
        Array.prototype.forEach.call($('quoteSeg').querySelectorAll('button'), function (x) {
          x.classList.toggle('on', x === b);
        });
        buildQuote(b.dataset.mode, false);
        b.blur();
      });
    });
    Array.prototype.forEach.call($('ladderSeg').querySelectorAll('button'), function (b) {
      b.addEventListener('click', function () {
        Array.prototype.forEach.call($('ladderSeg').querySelectorAll('button'), function (x) {
          x.classList.toggle('on', x === b);
        });
        ladderMetric = b.dataset.metric;
        buildLadder(false);
        b.blur();
      });
    });
    $('miCheck').addEventListener('change', function () {
      var on = $('miCheck').checked;
      buildDecember(on, false);
      $('decLegend').innerHTML = decLegendHTML(on);
    });
  }

  /* ================= init ================= */

  fillTexts();
  buildTimeline(true);
  buildQuote('rpm', true);
  buildDaily(true);
  buildSplit(true);
  buildLadder(true);
  buildLadderLegend();
  buildFolds(true);
  buildCities(true);
  buildDistance(true);
  buildDecember(false, true);
  initNav();
  initToggles();
})();

// ---------- fit each slide to the screen (bigger text for recording) ----------
(function () {
  function fit() {
    var slides = document.querySelectorAll('.slide');
    slides.forEach(function (s) {
      var w = s.querySelector('.wrap');
      if (!w) return;
      w.style.zoom = 1;
      var cs = getComputedStyle(s);
      var availH = s.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
      var availW = s.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      var z = Math.min(1.45, availH / w.scrollHeight, (availW - 56) / w.offsetWidth);
      w.style.zoom = Math.max(0.75, z).toFixed(3);
    });
  }
  window.addEventListener('load', fit);
  window.addEventListener('resize', function () { clearTimeout(fit._t); fit._t = setTimeout(fit, 120); });
})();
