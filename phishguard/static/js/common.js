/* PhishGuard shared helpers: navigation, fetch, formatting, toasts. */
(function () {
  "use strict";

  const PhishGuard = {};

  /* ---------------------------------------------------------------------- */
  /* DOM helpers                                                            */
  /* ---------------------------------------------------------------------- */

  PhishGuard.$ = (selector, root) => (root || document).querySelector(selector);
  PhishGuard.$$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  PhishGuard.escapeHtml = function (value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  };

  PhishGuard.formatPercent = function (value, digits) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    return (number * 100).toFixed(digits == null ? 1 : digits) + "%";
  };

  PhishGuard.formatNumber = function (value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    return number.toLocaleString("en-US");
  };

  PhishGuard.formatMs = function (value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    if (number < 1) {
      const micro = number * 1000;
      return (micro >= 10 ? Math.round(micro) : micro.toFixed(1)) + " µs";
    }
    if (number < 100) return number.toFixed(1) + " ms";
    return Math.round(number) + " ms";
  };

  PhishGuard.timeAgo = function (iso) {
    if (!iso) return "—";
    const then = new Date(iso);
    if (Number.isNaN(then.getTime())) return "—";
    const seconds = Math.max(0, Math.round((Date.now() - then.getTime()) / 1000));
    if (seconds < 45) return "just now";
    if (seconds < 3600) return Math.round(seconds / 60) + "m ago";
    if (seconds < 86400) return Math.round(seconds / 3600) + "h ago";
    if (seconds < 604800) return Math.round(seconds / 86400) + "d ago";
    return then.toLocaleDateString("en-US", { month: "short", day: "numeric" });
  };

  PhishGuard.riskClass = function (level) {
    const safe = ["critical", "high", "moderate", "low", "minimal"].includes(level) ? level : "minimal";
    return "risk-" + safe;
  };

  PhishGuard.pillClass = function (assessment) {
    const safe = assessment === "phishing" || assessment === "suspicious" ? assessment : "safe";
    return "pill-" + safe;
  };

  PhishGuard.debounce = function (fn, delay) {
    let handle;
    return function () {
      const args = arguments;
      clearTimeout(handle);
      handle = setTimeout(() => fn.apply(null, args), delay);
    };
  };

  /* ---------------------------------------------------------------------- */
  /* Network                                                                */
  /* ---------------------------------------------------------------------- */

  PhishGuard.fetchJSON = async function (url, options) {
    const response = await fetch(url, Object.assign({ headers: { Accept: "application/json" } }, options || {}));
    let payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      payload = null;
    }
    if (!response.ok) {
      const message = (payload && (payload.error || payload.message)) || "Request failed (" + response.status + ").";
      const failure = new Error(message);
      failure.status = response.status;
      failure.payload = payload;
      throw failure;
    }
    return payload;
  };

  /* ---------------------------------------------------------------------- */
  /* Toast                                                                  */
  /* ---------------------------------------------------------------------- */

  let toastTimer = null;

  PhishGuard.toast = function (message, kind) {
    const node = document.getElementById("toast");
    if (!node) return;
    node.textContent = message;
    node.classList.toggle("is-error", kind === "error");
    node.hidden = false;
    requestAnimationFrame(() => node.classList.add("is-visible"));
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      node.classList.remove("is-visible");
      setTimeout(() => { node.hidden = true; }, 280);
    }, kind === "error" ? 5200 : 3200);
  };

  /* ---------------------------------------------------------------------- */
  /* Navigation                                                             */
  /* ---------------------------------------------------------------------- */

  document.addEventListener("DOMContentLoaded", function () {
    const toggle = document.getElementById("nav-toggle");
    const links = document.getElementById("nav-links");
    if (toggle && links) {
      toggle.addEventListener("click", function () {
        const open = links.classList.toggle("is-open");
        toggle.setAttribute("aria-expanded", open ? "true" : "false");
      });
      links.addEventListener("click", function (event) {
        if (event.target.closest("a")) {
          links.classList.remove("is-open");
          toggle.setAttribute("aria-expanded", "false");
        }
      });
      document.addEventListener("click", function (event) {
        if (!links.contains(event.target) && !toggle.contains(event.target)) {
          links.classList.remove("is-open");
          toggle.setAttribute("aria-expanded", "false");
        }
      });
    }

    const year = document.getElementById("year");
    if (year) year.textContent = String(new Date().getFullYear());
  });

  window.PhishGuard = PhishGuard;
})();
