/* PhishGuard model lab: leaderboard, SVG charts, confusion matrices, live telemetry. */
(function () {
  "use strict";

  const { $, $$, escapeHtml, formatPercent, formatNumber, formatMs, riskClass, timeAgo, fetchJSON } = window.PhishGuard;

  const state = {
    metadata: null,
    live: null,
    models: [],
    best: null,
    hiddenCurves: new Set(),
    pollHandle: null,
  };

  const PALETTE_FALLBACK = "#22d3ee";

  function safeColor(value) {
    return /^#[0-9a-fA-F]{3,8}$/.test(String(value || "")) ? value : PALETTE_FALLBACK;
  }

  function safeUrl(value) {
    return /^https?:\/\//i.test(String(value || "")) ? value : "";
  }

  function pct(value, digits) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    return (number * 100).toFixed(digits == null ? 1 : digits) + "%";
  }

  function metricTone(value) {
    if (value >= 0.97) return "#34d399";
    if (value >= 0.94) return "#22d3ee";
    if (value >= 0.9) return "#fbbf24";
    return "#fb7185";
  }

  function svgWrap(width, height, label, inner) {
    return (
      '<svg viewBox="0 0 ' + width + " " + height + '" role="img" aria-label="' + escapeHtml(label) +
      '" preserveAspectRatio="xMidYMid meet">' + inner + "</svg>"
    );
  }

  function gridLines(pad, plotW, plotH, countX, countY) {
    let out = "";
    for (let i = 0; i <= countX; i += 1) {
      const x = pad.l + (plotW * i) / countX;
      out += '<line class="svg-grid-line" x1="' + x.toFixed(1) + '" y1="' + pad.t + '" x2="' + x.toFixed(1) + '" y2="' + (pad.t + plotH) + '"></line>';
    }
    for (let i = 0; i <= countY; i += 1) {
      const y = pad.t + (plotH * i) / countY;
      out += '<line class="svg-grid-line" x1="' + pad.l + '" y1="' + y.toFixed(1) + '" x2="' + (pad.l + plotW) + '" y2="' + y.toFixed(1) + '"></line>';
    }
    return out;
  }

  /* ---------------------------------------------------------------------- */
  /* KPI cards                                                              */
  /* ---------------------------------------------------------------------- */

  function renderKPIs() {
    const metadata = state.metadata;
    const dataset = metadata.dataset || {};
    const models = state.models;
    const best = state.best || models[0];
    if (!best) return;

    const peak = models.reduce(function (winner, model) {
      return model.accuracy > winner.accuracy ? model : winner;
    }, models[0]);
    const bestAuc = models.reduce(function (winner, model) {
      return model.roc_auc > winner.roc_auc ? model : winner;
    }, models[0]);
    const latencies = models.map((model) => Number(model.latency_ms) || 0);
    const declaredLatency = Number(metadata.inference_ms);
    const totalLatency = Number.isFinite(declaredLatency) && declaredLatency > 0
      ? declaredLatency
      : latencies.reduce((sum, value) => sum + value, 0);

    $("#kpi-accuracy").innerHTML = (peak.accuracy * 100).toFixed(1) + "<span>%</span>";
    $("#kpi-accuracy-sub").textContent = peak.model + " · " + models.length + " models evaluated";
    $("#kpi-f1").innerHTML = (best.f1 * 100).toFixed(1) + "<span>%</span>";
    $("#kpi-f1-sub").textContent = best.model + " selected";
    $("#kpi-auc").innerHTML = pct(bestAuc.roc_auc, 2) + "<span></span>";
    $("#kpi-auc-sub").textContent = bestAuc.model;
    $("#kpi-latency").textContent = formatMs(totalLatency);
    $("#kpi-eval").innerHTML = formatNumber(dataset.test_rows) + "<span> held out</span>";
    $("#kpi-eval-sub").textContent =
      formatNumber(dataset.domains) + " domains · " + formatNumber(dataset.rows) + " total";

    $("#meta-generated").textContent = metadata.generated_at
      ? new Date(metadata.generated_at).toLocaleString("en-US", { dateStyle: "medium", timeStyle: "short" })
      : "—";
    $("#meta-best").textContent = metadata.best_model_name || "—";
    $("#meta-bundle").textContent = metadata.bundle_size_mb ? metadata.bundle_size_mb + " MB" : "—";
    $("#model-count").textContent = String(models.length);
    $("#live-models").textContent = String(models.length);
  }

  /* ---------------------------------------------------------------------- */
  /* Leaderboard                                                            */
  /* ---------------------------------------------------------------------- */

  function renderLeaderboard() {
    const body = $("#leaderboard-body");
    const models = state.models;
    body.innerHTML = models
      .map(function (model, index) {
        const accuracy = Number(model.accuracy) || 0;
        const f1 = Number(model.f1) || 0;
        const accWidth = Math.max(2, Math.min(100, (accuracy * 100 - 90) * 10));
        const f1Width = Math.max(2, Math.min(100, (f1 * 100 - 90) * 10));
        const isBest = model.key === state.metadata.best_model;
        return (
          '<tr class="' + (isBest ? "is-best" : "") + '">' +
          '<td><span class="rank-badge ' + (index === 0 ? "rank-1" : "") + '">' + (index + 1) + "</span></td>" +
          '<td><div class="model-cell"><span class="model-dot" style="--dot:' + safeColor(model.color) + '"></span>' +
          "<strong>" + escapeHtml(model.model) + "</strong>" +
          (isBest ? '<span class="best-tag">BEST</span>' : "") + "</div></td>" +
          '<td class="num"><div class="metric-bar"><div class="metric-bar-track"><span style="width:' +
          accWidth.toFixed(1) + "%;--bar:" + metricTone(accuracy) + '"></span></div><span>' + pct(accuracy, 2) + "</span></div></td>" +
          '<td class="num">' + pct(model.precision, 2) + "</td>" +
          '<td class="num">' + pct(model.recall, 2) + "</td>" +
          '<td class="num"><div class="metric-bar"><div class="metric-bar-track"><span style="width:' +
          f1Width.toFixed(1) + "%;--bar:#8b5cf6" + '"></span></div><span>' + pct(f1, 2) + "</span></div></td>" +
          '<td class="num">' + pct(model.roc_auc, 3) + "</td>" +
          '<td class="num">' + formatMs(model.latency_ms) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  /* ---------------------------------------------------------------------- */
  /* ROC                                                                    */
  /* ---------------------------------------------------------------------- */

  function renderROCLegend() {
    $("#roc-legend").innerHTML = state.models
      .map(function (model) {
        return (
          '<span class="legend-item ' + (state.hiddenCurves.has(model.key) ? "is-off" : "") +
          '" data-key="' + escapeHtml(model.key) + '" role="button" tabindex="0" aria-pressed="' +
          (state.hiddenCurves.has(model.key) ? "false" : "true") + '">' +
          '<span class="legend-line" style="--swatch:' + safeColor(model.color) + '"></span>' +
          escapeHtml(model.short) +
          "</span>"
        );
      })
      .join("");
  }

  function renderROC() {
    const width = 560;
    const height = 340;
    const pad = { l: 48, r: 16, t: 16, b: 42 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;
    const x = (value) => pad.l + value * plotW;
    const y = (value) => pad.t + (1 - value) * plotH;

    let inner = gridLines(pad, plotW, plotH, 5, 5);
    inner +=
      '<line x1="' + x(0) + '" y1="' + y(1) + '" x2="' + x(1) + '" y2="' + y(0) +
      '" stroke="rgba(125,168,217,.22)" stroke-width="1" stroke-dasharray="4 4"></line>';

    for (let i = 0; i <= 5; i += 1) {
      const ratio = i / 5;
      inner +=
        '<text class="svg-axis-label" x="' + (pad.l - 8) + '" y="' + (y(ratio) + 3) +
        '" text-anchor="end">' + Math.round(ratio * 100) + "%</text>";
      inner +=
        '<text class="svg-axis-label" x="' + x(ratio) + '" y="' + (height - pad.b + 16) +
        '" text-anchor="middle">' + Math.round(ratio * 100) + "%</text>";
    }

    inner +=
      '<text class="svg-axis-title" x="' + (pad.l + plotW / 2) + '" y="' + (height - 4) +
      '" text-anchor="middle">False positive rate</text>';
    inner +=
      '<text class="svg-axis-title" transform="translate(12 ' + (pad.t + plotH / 2) +
      ') rotate(-90)" text-anchor="middle">True positive rate</text>';

    state.models.forEach(function (model) {
      if (state.hiddenCurves.has(model.key)) return;
      const roc = model.roc || {};
      const fprs = Array.isArray(roc) ? roc.map((point) => point.fpr) : roc.fpr || [];
      const tprs = Array.isArray(roc) ? roc.map((point) => point.tpr) : roc.tpr || [];
      if (fprs.length < 2 || tprs.length < 2) return;
      let path = "";
      fprs.forEach(function (fpr, index) {
        const tpr = Number(tprs[index]) || 0;
        path += (index === 0 ? "M" : "L") + x(Number(fpr) || 0).toFixed(2) + " " + y(tpr).toFixed(2) + " ";
      });
      inner +=
        '<path d="' + path.trim() + '" fill="none" stroke="' + safeColor(model.color) +
        '" stroke-width="' + (model.key === state.metadata.best_model ? "2.4" : "1.7") +
        '" stroke-linejoin="round" stroke-linecap="round" opacity="' +
        (model.key === state.metadata.best_model ? "1" : "0.82") + '">' +
        "<title>" + escapeHtml(model.model + " — AUC " + pct(model.roc_auc, 3)) + "</title></path>";
    });

    $("#roc-chart").innerHTML = svgWrap(width, height, "ROC curves for all evaluated models", inner);
    renderROCLegend();
  }

  $("#roc-legend").addEventListener("click", function (event) {
    const item = event.target.closest("[data-key]");
    if (!item) return;
    toggleCurve(item.getAttribute("data-key"));
  });

  $("#roc-legend").addEventListener("keydown", function (event) {
    if (event.key !== "Enter" && event.key !== " ") return;
    const item = event.target.closest("[data-key]");
    if (!item) return;
    event.preventDefault();
    toggleCurve(item.getAttribute("data-key"));
  });

  function toggleCurve(key) {
    if (state.hiddenCurves.has(key)) state.hiddenCurves.delete(key);
    else state.hiddenCurves.add(key);
    renderROC();
  }

  /* ---------------------------------------------------------------------- */
  /* Accuracy vs F1                                                         */
  /* ---------------------------------------------------------------------- */

  function renderMetricChart() {
    const width = 560;
    const height = 340;
    const pad = { l: 40, r: 12, t: 24, b: 58 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;
    const models = state.models;
    const values = [];
    models.forEach(function (model) {
      values.push(Number(model.accuracy) || 0, Number(model.f1) || 0);
    });
    const minValue = Math.min.apply(null, values);
    const yMin = Math.max(0, Math.floor((minValue * 100 - 1) / 5) * 5);
    const yMax = 100;
    const y = (value) => pad.t + (1 - (value * 100 - yMin) / (yMax - yMin)) * plotH;
    const baseline = y(yMin / 100);

    let inner = "";
    for (let tick = yMin; tick <= yMax; tick += 5) {
      const ty = y(tick / 100);
      inner +=
        '<line class="svg-grid-line" x1="' + pad.l + '" y1="' + ty.toFixed(1) + '" x2="' + (pad.l + plotW) +
        '" y2="' + ty.toFixed(1) + '"></line>' +
        '<text class="svg-axis-label" x="' + (pad.l - 8) + '" y="' + (ty + 3).toFixed(1) +
        '" text-anchor="end">' + tick + "%</text>";
    }

    const band = plotW / Math.max(models.length, 1);
    const barWidth = Math.min(16, band * 0.28);
    models.forEach(function (model, index) {
      const center = pad.l + band * (index + 0.5);
      const accuracy = Number(model.accuracy) || 0;
      const f1 = Number(model.f1) || 0;
      const accuracyTop = y(accuracy);
      const f1Top = y(f1);
      inner +=
        '<rect x="' + (center - barWidth - 1).toFixed(1) + '" y="' + accuracyTop.toFixed(1) +
        '" width="' + barWidth.toFixed(1) + '" height="' + Math.max(0, baseline - accuracyTop).toFixed(1) +
        '" rx="2" fill="#22d3ee" opacity="0.9"><title>' +
        escapeHtml(model.model + " accuracy " + pct(accuracy, 2)) + "</title></rect>";
      inner +=
        '<rect x="' + (center + 1).toFixed(1) + '" y="' + f1Top.toFixed(1) +
        '" width="' + barWidth.toFixed(1) + '" height="' + Math.max(0, baseline - f1Top).toFixed(1) +
        '" rx="2" fill="#8b5cf6" opacity="0.9"><title>' +
        escapeHtml(model.model + " F1 " + pct(f1, 2)) + "</title></rect>";
      inner +=
        '<text class="svg-axis-label" x="' + center.toFixed(1) + '" y="' + (height - pad.b + 16) +
        '" text-anchor="middle">' + escapeHtml(model.short) + "</text>";
    });

    inner +=
      '<line x1="' + pad.l + '" y1="' + baseline + '" x2="' + (pad.l + plotW) + '" y2="' + baseline +
      '" stroke="rgba(125,168,217,.3)" stroke-width="1"></line>';
    inner +=
      '<text class="svg-note" x="' + pad.l + '" y="' + (pad.t - 9) +
      '">Axis truncated at ' + yMin + "% for readability</text>";

    $("#metric-chart").innerHTML = svgWrap(width, height, "Accuracy and F1 by model", inner);
  }

  /* ---------------------------------------------------------------------- */
  /* Quality vs speed                                                       */
  /* ---------------------------------------------------------------------- */

  function renderSpeedChart() {
    const width = 560;
    const height = 340;
    const pad = { l: 46, r: 58, t: 24, b: 48 };
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;
    const models = state.models;

    const latencies = models.map((model) => Math.max(1e-6, Number(model.latency_ms) || 1e-6));
    const f1s = models.map((model) => Number(model.f1) || 0);
    const xMin = Math.min.apply(null, latencies);
    const xMax = Math.max.apply(null, latencies);
    const lo = Math.log10(xMin) - 0.18;
    const hi = Math.log10(Math.max(xMax, xMin * 1.01)) + 0.18;
    const x = (value) => pad.l + ((Math.log10(Math.max(value, 1e-6)) - lo) / (hi - lo)) * plotW;

    const yMin = Math.max(0, Math.floor((Math.min.apply(null, f1s) * 100 - 2) / 5) * 5);
    const yMax = 100;
    const y = (value) => pad.t + (1 - (value * 100 - yMin) / (yMax - yMin)) * plotH;

    let inner = "";
    for (let tick = yMin; tick <= yMax; tick += 5) {
      const ty = y(tick / 100);
      inner +=
        '<line class="svg-grid-line" x1="' + pad.l + '" y1="' + ty.toFixed(1) + '" x2="' + (pad.l + plotW) +
        '" y2="' + ty.toFixed(1) + '"></line>' +
        '<text class="svg-axis-label" x="' + (pad.l - 8) + '" y="' + (ty + 3).toFixed(1) +
        '" text-anchor="end">' + tick + "%</text>";
    }

    const xTicks = [xMin, Math.sqrt(xMin * xMax), xMax];
    xTicks.forEach(function (tick) {
      inner +=
        '<line class="svg-grid-line" x1="' + x(tick).toFixed(1) + '" y1="' + pad.t + '" x2="' + x(tick).toFixed(1) +
        '" y2="' + (pad.t + plotH) + '"></line>' +
        '<text class="svg-axis-label" x="' + x(tick).toFixed(1) + '" y="' + (height - pad.b + 16) +
        '" text-anchor="middle">' + (tick >= 0.01 ? tick.toFixed(2) : tick.toFixed(4)) + " ms</text>";
    });

    inner +=
      '<text class="svg-axis-title" x="' + (pad.l + plotW / 2) + '" y="' + (height - 4) +
      '" text-anchor="middle">Single-URL inference latency (log scale)</text>';
    inner +=
      '<text class="svg-axis-title" transform="translate(11 ' + (pad.t + plotH / 2) +
      ') rotate(-90)" text-anchor="middle">F1 score</text>';

    models.forEach(function (model) {
      const cx = x(Number(model.latency_ms) || 1e-6);
      const cy = y(Number(model.f1) || 0);
      const alignRight = cx > pad.l + plotW * 0.68;
      const labelX = alignRight ? cx - 10 : cx + 10;
      inner +=
        '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="' +
        (model.key === state.metadata.best_model ? "6.5" : "5") + '" fill="' + safeColor(model.color) +
        '" stroke="#071022" stroke-width="1.5"><title>' +
        escapeHtml(model.model + " — F1 " + pct(model.f1, 2) + " at " + formatMs(model.latency_ms)) +
        "</title></circle>";
      inner +=
        '<text class="svg-value-label" x="' + labelX.toFixed(1) + '" y="' + (cy + 3.5).toFixed(1) +
        '" text-anchor="' + (alignRight ? "end" : "start") + '">' + escapeHtml(model.short) + "</text>";
    });

    $("#speed-chart").innerHTML = svgWrap(width, height, "F1 score versus inference latency", inner);
  }

  /* ---------------------------------------------------------------------- */
  /* Confusion matrix                                                       */
  /* ---------------------------------------------------------------------- */

  function renderConfusionSelect() {
    const select = $("#confusion-select");
    select.innerHTML = state.models
      .map(function (model) {
        return (
          '<option value="' + escapeHtml(model.key) + '"' +
          (model.key === state.metadata.best_model ? " selected" : "") + ">" +
          escapeHtml(model.model) + "</option>"
        );
      })
      .join("");
  }

  function renderConfusion(key) {
    const model = state.models.find((item) => item.key === key) || state.best;
    if (!model) return;
    const matrix = model.confusion_matrix || { tn: 0, fp: 0, fn: 0, tp: 0 };
    const benignTotal = matrix.tn + matrix.fp;
    const phishingTotal = matrix.fn + matrix.tp;
    const cells = [
      { count: matrix.tn, label: "True negative", correct: true, share: benignTotal ? matrix.tn / benignTotal : 0 },
      { count: matrix.fp, label: "False positive", correct: false, share: benignTotal ? matrix.fp / benignTotal : 0 },
      { count: matrix.fn, label: "False negative", correct: false, share: phishingTotal ? matrix.fn / phishingTotal : 0 },
      { count: matrix.tp, label: "True positive", correct: true, share: phishingTotal ? matrix.tp / phishingTotal : 0 },
    ];

    const matrixHtml =
      '<div class="confusion">' +
      '<div></div><div class="confusion-label">Pred benign</div><div class="confusion-label">Pred phishing</div>' +
      '<div class="confusion-label">Actual benign</div>' +
      "<div>" + confusionCell(cells[0]) + "</div>" +
      "<div>" + confusionCell(cells[1]) + "</div>" +
      '<div class="confusion-label">Actual phishing</div>' +
      "<div>" + confusionCell(cells[2]) + "</div>" +
      "<div>" + confusionCell(cells[3]) + "</div>" +
      "</div>" +
      '<div class="matrix-metrics">' +
      matrixMetric(model.precision, "Precision", "of phishing calls correct") +
      matrixMetric(model.recall, "Recall", "phishing caught") +
      matrixMetric(model.specificity, "Specificity", "benign cleared") +
      matrixMetric(model.mcc, "MCC", "class-balanced score", false) +
      "</div>";

    $("#confusion-body").innerHTML = matrixHtml;
    renderRobustness();
  }

  function confusionCell(cell) {
    return (
      '<div class="confusion-cell ' + (cell.correct ? "is-correct" : "is-wrong") + '">' +
      "<strong>" + formatNumber(cell.count) + "</strong>" +
      "<small>" + escapeHtml(cell.label) + " · " + pct(cell.share, 1) + "</small></div>"
    );
  }

  function matrixMetric(value, label, detail, isPercent) {
    const number = Number(value);
    const display = isPercent === false ? number.toFixed(3) : pct(number, 2);
    return (
      '<div class="matrix-metric"><strong>' + display + "</strong><small>" + escapeHtml(label) +
      " · " + escapeHtml(detail) + "</small></div>"
    );
  }

  function renderRobustness() {
    const box = $("#robustness-box");
    const robustness = state.metadata.robustness || {};
    if (!Number.isFinite(Number(robustness.accuracy))) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    box.innerHTML =
      "<h4>Domain-disjoint robustness check</h4>" +
      '<div class="robustness-grid">' +
      "<div><strong>" + pct(robustness.accuracy, 1) + "</strong><small>accuracy</small></div>" +
      "<div><strong>" + pct(robustness.f1, 1) + "</strong><small>F1</small></div>" +
      "<div><strong>" + pct(robustness.roc_auc, 2) + "</strong><small>ROC-AUC</small></div>" +
      "</div><p>" +
      escapeHtml(robustness.model || state.metadata.best_model_name) +
      " re-trained with " + formatNumber(robustness.train_size) + " URLs and tested on " +
      formatNumber(robustness.test_size) + " URLs whose registered domains never appear in training. " +
      "This is the stricter, more realistic estimate.</p>";
  }

  /* ---------------------------------------------------------------------- */
  /* Feature importance                                                     */
  /* ---------------------------------------------------------------------- */

  function renderImportance() {
    const items = (state.metadata.feature_importance || []).slice(0, 12);
    const top = items.length ? Math.max.apply(null, items.map((item) => Number(item.importance) || 0)) : 1;
    if (!items.length) {
      $("#importance-list").innerHTML = '<div class="chart-empty">No importances available.</div>';
      return;
    }
    $("#importance-list").innerHTML = items
      .map(function (item) {
        const width = Math.max(1, ((Number(item.importance) || 0) / top) * 100);
        return (
          '<div class="importance-row" title="' + escapeHtml(item.group + " · " + item.importance) + '">' +
          "<strong>" + escapeHtml(item.label) + "</strong>" +
          "<span>" + pct(item.importance, 2) + "</span>" +
          '<div class="importance-track"><span style="width:' + width.toFixed(1) + '%"></span></div></div>'
        );
      })
      .join("");
  }

  /* ---------------------------------------------------------------------- */
  /* Live telemetry                                                         */
  /* ---------------------------------------------------------------------- */

  function renderLive(live) {
    if (!live) return;
    state.live = live;
    $("#live-total").textContent = formatNumber(live.total_scans);
    $("#live-phishing").textContent = formatNumber(live.phishing_scans);
    $("#live-suspicious").textContent = formatNumber(live.suspicious_scans);
    $("#live-safe").textContent = formatNumber(live.safe_scans);
    $("#live-risk").textContent = (Number(live.avg_risk) || 0).toFixed(1);
    $("#live-consensus").textContent = (Number(live.avg_consensus) || 0).toFixed(0) + "%";

    const consensusPill = $("#live-consensus-pill");
    if (!live.total_scans) {
      consensusPill.textContent = "Waiting for scans";
    } else if (live.avg_consensus >= 89) {
      consensusPill.textContent = "Strong consensus";
    } else if (live.avg_consensus >= 55) {
      consensusPill.textContent = "Majority agreement";
    } else {
      consensusPill.textContent = "Split decisions";
    }

    const trend = live.trend || [];
    const maxCount = Math.max.apply(null, trend.map((point) => point.count).concat([1]));
    $("#trend-bars").innerHTML = trend
      .map(function (point) {
        const height = point.count ? Math.max(6, (point.count / maxCount) * 100) : 3;
        return (
          '<div class="trend-bar" title="' + escapeHtml(point.date + " · " + point.count + " scans") + '">' +
          '<span style="height:' + height.toFixed(1) + '%"></span>' +
          "<small>" + escapeHtml(point.label) + "</small></div>"
        );
      })
      .join("");

    const agreement = (live.model_stats || []).filter((item) => item.scans > 0);
    if (!agreement.length) {
      $("#live-agreement").innerHTML =
        '<div class="chart-empty">No scans yet. Run one from the scanner to populate live analytics.</div>';
    } else {
      agreement.sort((a, b) => b.agreement_rate - a.agreement_rate);
      $("#live-agreement").innerHTML = agreement
        .map(function (item) {
          return (
            '<div class="agreement-row" title="' + escapeHtml(item.name + " · " + item.scans + " scans · avg probability " + pct(item.avg_probability / 100, 1)) + '">' +
            '<span class="name">' + escapeHtml(item.short) + "</span>" +
            '<div class="agreement-track"><span style="width:' + Math.max(2, Math.min(100, item.agreement_rate)).toFixed(1) +
            "%;background:" + safeColor(item.color) + '"></span></div>' +
            "<strong>" + Number(item.agreement_rate).toFixed(1) + "%</strong></div>"
          );
        })
        .join("");
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Provenance                                                             */
  /* ---------------------------------------------------------------------- */

  function renderProvenance() {
    const dataset = state.metadata.dataset || {};
    const sources = dataset.sources || {};
    const counts = dataset.source_counts || {};
    const names = Object.keys(counts).length
      ? Object.keys(counts)
      : Object.keys(sources);

    if (!names.length) {
      $("#provenance-body").innerHTML =
        '<tr><td colspan="4">Source metadata is unavailable. Re-run <code>python -m data.prepare_dataset</code> and <code>python -m ml.train</code>.</td></tr>';
      return;
    }

    names.sort(function (a, b) {
      const totalA = (counts[a] && (counts[a].benign + counts[a].phishing)) || 0;
      const totalB = (counts[b] && (counts[b].benign + counts[b].phishing)) || 0;
      return totalB - totalA;
    });

    $("#provenance-body").innerHTML = names
      .map(function (key) {
        const meta = sources[key] || { name: key, url: "", license: "" };
        const count = counts[key] || { benign: 0, phishing: 0 };
        const total = count.benign + count.phishing;
        const url = safeUrl(meta.url);
        const reference = url
          ? '<a href="' + escapeHtml(url) + '" target="_blank" rel="noopener">' +
            escapeHtml(new URL(url).hostname.replace(/^www\./, "")) + "</a>"
          : '<span class="meta-chip">' + escapeHtml(meta.url || "local collection") + "</span>";
        return (
          "<tr><td>" + escapeHtml(meta.name || key) + "</td>" +
          "<td><strong>" + formatNumber(total) + "</strong> URLs" +
          '<div class="chart-sub">' + formatNumber(count.benign) + " benign · " +
          formatNumber(count.phishing) + " phishing</div></td>" +
          '<td><span class="license-tag">' + escapeHtml(meta.license || "see source") + "</span></td>" +
          "<td>" + reference + "</td></tr>"
        );
      })
      .join("");
  }

  /* ---------------------------------------------------------------------- */
  /* Boot                                                                   */
  /* ---------------------------------------------------------------------- */

  function handleError(error) {
    console.error("[analytics]", error);
    const panel = $("#analytics-error");
    panel.hidden = false;
    panel.scrollIntoView({ behavior: "smooth", block: "center" });
    $$(".analytics-section").forEach(function (section) {
      if (section.id !== "methodology" && section.id !== "provenance") section.hidden = true;
    });
    const meta = $("#analytics-meta");
    if (meta) meta.hidden = true;
    const kpis = $("#kpi-grid");
    if (kpis) kpis.hidden = true;
  }

  async function load() {
    try {
      const payload = await fetchJSON("/api/analytics");
      state.metadata = payload.metadata || {};
      state.live = payload.live || {};
      state.models = (payload.metadata && payload.metadata.models ? payload.metadata.models : []).slice();
      state.models.sort(function (a, b) {
        const f1Diff = (Number(b.f1) || 0) - (Number(a.f1) || 0);
        return Math.abs(f1Diff) > 1e-9 ? f1Diff : (Number(b.accuracy) || 0) - (Number(a.accuracy) || 0);
      });
      state.best = state.models.find((model) => model.key === state.metadata.best_model) || state.models[0];

      if (!state.best) throw new Error("No model metrics were found.");
      renderKPIs();
      renderLeaderboard();
      renderROC();
      renderMetricChart();
      renderSpeedChart();
      renderConfusionSelect();
      renderConfusion(state.metadata.best_model);
      renderImportance();
      renderLive(payload.live);
      renderProvenance();
    } catch (error) {
      handleError(error);
    }
  }

  $("#confusion-select").addEventListener("change", function (event) {
    renderConfusion(event.target.value);
  });

  load();

  // Refresh only the live panels, leaving heavy charts untouched.
  state.pollHandle = setInterval(async function () {
    if (document.hidden) return;
    try {
      const live = await fetchJSON("/api/stats");
      renderLive(live);
    } catch (error) {
      /* Telemetry is best-effort. */
    }
  }, 30000);

  window.addEventListener("beforeunload", function () {
    clearInterval(state.pollHandle);
  });
})();
