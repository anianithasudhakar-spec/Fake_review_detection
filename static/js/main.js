/* main.js — shared utilities across all pages */

// ── Mobile nav toggle ──────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  const toggle = document.getElementById("navToggle");
  const links  = document.getElementById("navLinks");
  if (toggle && links) {
    toggle.addEventListener("click", () => links.classList.toggle("open"));
  }
});

// ── Utility helpers ────────────────────────────────────────

/**
 * Highlight an array of suspicious words/phrases inside plain text.
 * Returns HTML string with <mark> tags wrapped around matches.
 */
function highlightWords(text, words) {
  if (!words || words.length === 0) return escapeHtml(text);
  let html = escapeHtml(text);
  // Sort longest phrases first so "best ever" matches before "best"
  const sorted = [...words].sort((a, b) => b.length - a.length);
  sorted.forEach(word => {
    const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(`(${escaped})`, "gi");
    html = html.replace(re, '<mark class="red">$1</mark>');
  });
  return html;
}

/**
 * Escape HTML special characters to prevent XSS.
 */
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Format a UTC ISO timestamp to a readable local string.
 */
function formatDate(isoStr) {
  if (!isoStr) return "—";
  const d = new Date(isoStr + (isoStr.endsWith("Z") ? "" : "Z"));
  return d.toLocaleString(undefined, {
    month: "short", day: "numeric", year: "numeric",
    hour: "2-digit", minute: "2-digit"
  });
}

/**
 * Build a verdict badge HTML string.
 */
function verdictBadge(verdict) {
  const cls = verdict === "Fake" ? "badge-fake" : "badge-genuine";
  const icon = verdict === "Fake" ? "🚩" : "✅";
  return `<span class="badge ${cls}">${icon} ${verdict}</span>`;
}

/**
 * Truncate a string to max characters.
 */
function truncate(str, max = 120) {
  if (!str) return "";
  return str.length > max ? str.slice(0, max) + "…" : str;
}
