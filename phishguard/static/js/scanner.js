/* PhishGuard scanner: live URL inspection, results and recent activity. */
(function () {
  "use strict";

  const { $, $$, escapeHtml, formatPercent, formatNumber, formatMs, timeAgo, riskClass, pillClass, toast, fetchJSON } = window.PhishGuard;

  const form = $("#scan-form");
  const input = $("#url-input");
  const clearButton = $("#clear-input");
  const scanButton = $("#scan-btn");
  const resultsSection = $("#results-section");
  const charCount = $("#char-count");
  const examplesRoot = $("#example-chips");

  let lastResult = null;
  let busy = false;
  let statsTimer = null;

  const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 70;

  function safeColor(value) {
    return /^#[0-9a-fA-F]{3,8}$/.test(String(value || "")) ? value : "#22d3ee";
  }

  /* ---------------------------------------------------------------------- */
  /* Input                                                                  */
  /* ---------------------------------------------------------------------- */

  function updateInputState() {
    const length = input.value.length;
    charCount.textContent = length + " / 2048";
    clearButton.hidden = length === 0;
    input.removeAttribute("aria-invalid");
  }

  function setBusy(value) {
    busy = value;
    scanButton.disabled = value;
    scanButton.classList.toggle("is-loading", value);
    scanButton.setAttribute("aria-busy", value ? "true" : "false");
  }

  function showError(message) {
    toast(message, "error");
    input.setAttribute("aria-invalid", "true");
    input.focus();
  }

  function fillAndScan(url) {
    input.value = url;
    updateInputState();
    form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event("submit", { cancelable: true }));
  }

  /* ---------------------------------------------------------------------- */
  /* Examples                                                               */
  /* ---------------------------------------------------------------------- */

  async function loadExamples() {
    if (!examplesRoot) return;
    try {
      const payload = await fetchJSON("/api/examples");
      const examples = (payload && payload.examples) || [];
      if (!examples.length) {
        examplesRoot.innerHTML = '<span class="chip chip-ghost">Type any URL to begin</span>';
        return;
      }
      examplesRoot.innerHTML = examples
        .slice(0, 4)
        .map(function (example) {
          const label = example.label === "phishing" ? "phish" : "safe";
          const domain = (function () {
            try {
              return new URL(example.url).hostname.replace(/^www\./, "");
            } catch (error) {
              return example.url.slice(0, 26);
            }
          })();
          return (
            '<button type="button" class="chip ' +
            (label === "phish" ? "chip-danger" : "") +
            '" data-url="' +
            escapeHtml(example.url) +
            '" title="' +
            escapeHtml(example.url) +
            '">' +
            escapeHtml(domain) +
            " · " +
            (label === "phish" ? "phishing" : "benign") +
            "</button>"
          );
        })
        .join("");
    } catch (error) {
      examplesRoot.innerHTML = '<span class="chip chip-ghost">PayPal · GitHub · DHL tracking</span>';
    }
  }

  examplesRoot.addEventListener("click", function (event) {
    const chip = event.target.closest("[data-url]");
    if (chip) fillAndScan(chip.getAttribute("data-url"));
  });

  /* ---------------------------------------------------------------------- */
  /* Results                                                                */
  /* ---------------------------------------------------------------------- */

  function renderVerdict(result) {
    const panel = $("#verdict-panel");
    panel.classList.remove("risk-critical", "risk-high", "risk-moderate", "risk-low", "risk-minimal");
    panel.classList.add(riskClass(result.risk_level));

    const score = Math.max(0, Math.min(100, Number(result.risk_score) || 0));
    const progress = $("#gauge-progress");
    progress.style.strokeDasharray = String(GAUGE_CIRCUMFERENCE);
    progress.style.strokeDashoffset = String(GAUGE_CIRCUMFERENCE * (1 - score / 100));

    $("#risk-score").textContent = score.toFixed(0);
    $("#result-url").textContent = result.url;
    $("#result-url").title = result.url;
    $("#scan-timing").textContent =
      formatMs(result.timing && result.timing.total_ms) + " · " +
      formatNumber(result.feature_profile ? result.feature_profile.length : 48) + " features · no page fetched";

    const badge = $("#verdict-badge");
    badge.textContent =
      result.assessment === "phishing" ? "Phishing" : result.assessment === "suspicious" ? "Suspicious" : "Likely safe";

    $("#verdict-title").textContent = result.headline;
    $("#verdict-summary").textContent = buildSummary(result);

    const meta = [
      ["Domain", result.info.registrable_domain || result.info.hostname],
      ["Scheme", (result.info.scheme || "").toUpperCase()],
      ["TLD", "." + (result.info.tld || "—")],
      ["Confidence", result.confidence_label + " · " + formatPercent(result.confidence, 0)],
      ["Consensus", formatNumber(result.consensus.agreeing) + "/" + formatNumber(result.consensus.total)],
    ];
    $("#verdict-meta").innerHTML = meta
      .map(function (pair) {
        return (
          '<span class="meta-chip">' + escapeHtml(pair[0]) + " <strong>" + escapeHtml(pair[1]) + "</strong></span>"
        );
      })
      .join("");

    $("#verdict-echo").textContent = result.assessment === "phishing" ? "Do not proceed" : result.assessment === "suspicious" ? "Verify first" : "Low risk";
  }

  function buildSummary(result) {
    const consensus = result.consensus;
    if (result.assessment === "phishing") {
      return (
        consensus.agreeing + " of " + consensus.total + " models classify this URL as phishing. " +
        "The deciding model (" + result.model.name + ") assigns a " + result.risk_score.toFixed(1) +
        "% risk score, so the page should not be trusted with credentials or payments."
      );
    }
    if (result.assessment === "suspicious") {
      return (
        "The ensemble is divided: " + consensus.phishing_votes + " of " + consensus.total +
        " models lean phishing. " + result.model.name + " gives this URL a " + result.risk_score.toFixed(1) +
        "% risk score. Treat it as unverified until you confirm the domain independently."
      );
    }
    return (
      result.model.name + " places this URL at a " + result.risk_score.toFixed(1) +
      "% risk score, and " + consensus.agreeing + " of " + consensus.total +
      " models agree it looks benign. Encryption and domain reputation still deserve a quick check before signing in."
    );
  }

  function renderConsensus(result) {
    const consensus = result.consensus;
    $("#consensus-label").textContent = consensus.label;
    $("#consensus-fill").style.width = Math.max(2, Math.min(100, consensus.percent)) + "%";
    $("#consensus-summary").textContent = consensus.summary;

    $("#model-grid").innerHTML = result.models
      .map(function (model) {
        const classes = ["model-card"];
        if (model.is_best) classes.push("is-best");
        if (model.vote === "phishing") classes.push("is-flagged");
        const tag = model.is_best ? "Decision maker" : model.vote === "phishing" ? "Flags phishing" : "Benign vote";
        return (
          '<div class="' + classes.join(" ") + '" title="' +
          escapeHtml(model.name + " — " + formatPercent(model.probability, 1) + " phishing probability") + '">' +
          '<div class="model-top"><span class="model-name">' + escapeHtml(model.short) + "</span>" +
          '<span class="model-prob">' + (model.probability * 100).toFixed(1) + "%</span></div>" +
          '<div class="model-bar"><span style="width:' + (model.probability * 100).toFixed(1) +
          "%;--model-color:" + safeColor(model.color) + '"></span></div>' +
          '<span class="model-tag">' + escapeHtml(tag) + "</span></div>"
        );
      })
      .join("");
  }

  function renderSignals(result) {
    $("#signal-count").textContent = String(result.signals.length);
    $("#signals-list").innerHTML = result.signals
      .map(function (signal) {
        const icon = signal.kind === "trust" ? "✓" : "!";
        const points = signal.points ? (signal.points > 0 ? "+" : "−") + Math.abs(signal.points) : "0";
        return (
          '<div class="signal severity-' + escapeHtml(signal.severity) + '">' +
          '<span class="signal-icon">' + icon + "</span>" +
          '<div class="signal-body"><div class="signal-title">' + escapeHtml(signal.label) +
          '<span class="signal-points">' + points + "</span></div>" +
          '<p class="signal-detail">' + escapeHtml(signal.detail) + "</p></div></div>"
        );
      })
      .join("");
  }

  function renderDrivers(result) {
    const drivers = result.top_drivers || [];
    $("#feature-list").innerHTML = drivers
      .map(function (driver) {
        const magnitude = Math.min(Math.abs(driver.direction || 0), 2) / 2;
        const width = Math.max(3, magnitude * 100);
        const left = (driver.direction || 0) < 0;
        const color = left ? "#34d399" : driver.direction > 0.25 ? "#fb7185" : "#8296b3";
        return (
          '<div class="feature-row">' +
          '<div class="feature-label"><strong>' + escapeHtml(driver.label) + "</strong>" +
          "<small>" + escapeHtml(driver.group) + " · benign " + escapeHtml(driver.benign_display) +
          " · phishing " + escapeHtml(driver.phishing_display) + "</small></div>" +
          '<div class="feature-value">' + escapeHtml(driver.display_value) + "</div>" +
          '<div class="feature-track"><span class="' + (left ? "is-left" : "") + '" style="width:' + width.toFixed(1) +
          "%;--bar-color:" + color + '"></span></div></div>'
        );
      })
      .join("");

    const rows = (result.feature_profile || [])
      .map(function (feature) {
        const weight = (feature.importance || 0) * 100;
        return (
          "<tr><td>" + escapeHtml(feature.label) + "</td><td>" + escapeHtml(feature.display_value) + "</td><td>" +
          escapeHtml(feature.benign_display) + "</td><td>" + escapeHtml(feature.phishing_display) + "</td><td>" +
          weight.toFixed(2) + "%</td></tr>"
        );
      })
      .join("");
    $("#feature-table-body").innerHTML = rows;
  }

  function renderRecommendations(result) {
    $("#recommendations").innerHTML = result.recommendations
      .map(function (item) {
        return "<li>" + escapeHtml(item) + "</li>";
      })
      .join("");
  }

  function renderResult(result) {
    lastResult = result;
    resultsSection.hidden = false;
    renderVerdict(result);
    renderConsensus(result);
    renderSignals(result);
    renderDrivers(result);
    renderRecommendations(result);
    requestAnimationFrame(function () {
      resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  /* ---------------------------------------------------------------------- */
  /* Stats + recent scans                                                    */
  /* ---------------------------------------------------------------------- */

  function renderStats(stats) {
    if (!stats) return;
    const total = document.getElementById("stat-total");
    const phishing = document.getElementById("stat-phishing");
    const suspicious = document.getElementById("stat-suspicious");
    if (total) total.textContent = formatNumber(stats.total_scans);
    if (phishing) phishing.textContent = formatNumber(stats.phishing_scans);
    if (suspicious) suspicious.textContent = formatNumber(stats.suspicious_scans);
    renderRecent(stats.recent || []);
  }

  function renderRecent(entries) {
    const body = document.getElementById("recent-body");
    if (!body) return;
    if (!entries.length) {
      body.innerHTML = '<tr class="empty-row"><td colspan="5">No scans yet. Inspect a URL above to populate this feed.</td></tr>';
      return;
    }
    body.innerHTML = entries
      .map(function (entry) {
        const label = entry.domain || entry.url || "—";
        const meter =
          '<div class="risk-cell">' +
          '<span class="risk-meter"><span class="meter-' + escapeHtml(entry.risk_level) + '" style="width:' +
          Math.max(2, Math.min(100, Number(entry.risk_score) || 0)).toFixed(0) + '%"></span></span>' +
          "<span>" + (Number(entry.risk_score) || 0).toFixed(0) + "</span></div>";
        return (
          "<tr>" +
          '<td class="domain-cell" title="' + escapeHtml(entry.url) + '">' + escapeHtml(label) + "</td>" +
          '<td><span class="assessment-pill ' + pillClass(entry.assessment) + '">' + escapeHtml(entry.assessment) + "</span></td>" +
          "<td>" + meter + "</td>" +
          '<td><span class="meta-chip">' + escapeHtml(entry.model || "—") + "</span></td>" +
          '<td title="' + escapeHtml(entry.timestamp) + '">' + escapeHtml(timeAgo(entry.timestamp)) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  async function refreshStats() {
    try {
      const stats = await fetchJSON("/api/stats");
      renderStats(stats);
    } catch (error) {
      /* Stats are non-critical. */
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Scan                                                                   */
  /* ---------------------------------------------------------------------- */

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    if (busy) return;
    const value = input.value.trim();
    if (!value) {
      showError("Please enter a URL to scan.");
      return;
    }
    if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(value)) {
      input.value = "https://" + value;
    }
    setBusy(true);
    try {
      const payload = await fetchJSON("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ url: input.value.trim() }),
      });
      if (!payload || !payload.result) throw new Error("The server returned an empty result.");
      renderResult(payload.result);
      refreshStats();
    } catch (error) {
      showError(error.message || "The URL could not be scanned.");
    } finally {
      setBusy(false);
    }
  });

  input.addEventListener("input", updateInputState);

  input.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  clearButton.addEventListener("click", function () {
    input.value = "";
    updateInputState();
    input.focus();
  });

  $("#scan-another").addEventListener("click", function () {
    window.scrollTo({ top: 0, behavior: "smooth" });
    setTimeout(function () {
      input.focus();
      input.select();
    }, 420);
  });

  $("#copy-result").addEventListener("click", async function () {
    if (!lastResult) return;
    const text = JSON.stringify(lastResult, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      toast("Full scan JSON copied to clipboard.");
    } catch (error) {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "true");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try {
        document.execCommand("copy");
        toast("Full scan JSON copied to clipboard.");
      } catch (fallbackError) {
        toast("Clipboard access was blocked by the browser.", "error");
      }
      area.remove();
    }
  });

  /* ---------------------------------------------------------------------- */

  updateInputState();
  loadExamples();
  refreshStats();
  statsTimer = setInterval(function () {
    if (!document.hidden) refreshStats();
  }, 60000);

  window.addEventListener("beforeunload", function () {
    clearInterval(statsTimer);
  });
})();
