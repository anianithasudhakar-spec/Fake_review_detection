/* history.js — Dashboard & History page logic (uses Chart.js) */

document.addEventListener("DOMContentLoaded", () => {
  loadStats();
  loadHistory();

  // Filter verdicts
  document.getElementById("filterVerdict").addEventListener("change", () => {
    loadHistory();
  });
});

let pieChart = null;

// ── Load aggregate stats ────────────────────────────────────
async function loadStats() {
  try {
    const resp = await fetch("/api/stats");
    const data = await resp.json();

    document.getElementById("dTotal").textContent      = data.total      || "0";
    document.getElementById("dFakePct").textContent    = (data.fake_pct    || 0) + "%";
    document.getElementById("dGenuinePct").textContent = (data.genuine_pct || 0) + "%";
    document.getElementById("dAvgConf").textContent    = (data.avg_confidence || 0) + "%";

    // Pie chart
    renderPieChart(data.genuine_count || 0, data.fake_count || 0);

    // Top reasons
    renderTopReasons(data.top_reasons || []);

  } catch (err) {
    console.error("Stats error:", err);
  }
}

// ── Chart.js pie chart ──────────────────────────────────────
function renderPieChart(genuine, fake) {
  const ctx = document.getElementById("pieChart").getContext("2d");

  if (pieChart) pieChart.destroy();

  if (genuine === 0 && fake === 0) {
    document.getElementById("pieChart").parentElement.innerHTML =
      `<div class="empty-state" style="padding:40px">No data yet.<br/>Analyze some reviews first!</div>`;
    return;
  }

  pieChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Genuine", "Fake"],
      datasets: [{
        data: [genuine, fake],
        backgroundColor: ["#22c55e", "#ef4444"],
        borderColor:     ["#15803d", "#b91c1c"],
        borderWidth: 2,
        hoverOffset: 8,
      }]
    },
    options: {
      responsive: true,
      cutout: "60%",
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => {
              const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
              const pct   = total ? ((ctx.parsed / total) * 100).toFixed(1) : 0;
              return ` ${ctx.label}: ${ctx.parsed} (${pct}%)`;
            }
          }
        }
      }
    }
  });
}

// ── Render top flagged reasons ──────────────────────────────
function renderTopReasons(reasons) {
  const container = document.getElementById("topReasonsList");
  if (!reasons || reasons.length === 0) {
    container.innerHTML = `<div class="empty-state">No flagged reviews yet.</div>`;
    return;
  }

  const max = Math.max(...reasons.map(r => r.count), 1);
  container.innerHTML = reasons.map(r => {
    const pct = Math.round((r.count / max) * 100);
    return `
      <div class="reason-row">
        <div class="reason-label">${escapeHtml(r.reason)}</div>
        <div style="display:flex;align-items:center;gap:8px;">
          <div class="reason-bar-wrap" style="flex:1">
            <div class="reason-bar" style="width:${pct}%"></div>
          </div>
          <span class="reason-pct">${r.count}</span>
        </div>
      </div>
    `;
  }).join("");
}

// ── Load recent history ─────────────────────────────────────
async function loadHistory() {
  const verdict = document.getElementById("filterVerdict").value;
  const tbody   = document.getElementById("historyBody");
  tbody.innerHTML = `<tr><td colspan="6" class="empty-state">Loading…</td></tr>`;

  try {
    const resp  = await fetch("/api/history");
    let   items = await resp.json();

    // Client-side filter
    if (verdict) items = items.filter(i => i.verdict === verdict);

    if (!items || items.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-state">No history yet. Start by analyzing a review!</td></tr>`;
      return;
    }

    tbody.innerHTML = items.map(item => `
      <tr>
        <td style="white-space:nowrap;font-size:.78rem;color:var(--text-muted)">${formatDate(item.created_at)}</td>
        <td class="preview-cell">
          <div class="preview-text">${escapeHtml(item.review)}</div>
        </td>
        <td style="text-transform:capitalize;font-size:.82rem;color:var(--text-muted)">${escapeHtml(item.category)}</td>
        <td>${verdictBadge(item.verdict)}</td>
        <td class="conf-cell"><strong>${item.confidence}%</strong></td>
        <td><span style="font-size:.75rem;text-transform:capitalize;color:var(--text-muted)">${escapeHtml(item.source || "single")}</span></td>
      </tr>
    `).join("");

  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-state">❌ Failed to load history.</td></tr>`;
    console.error("History error:", err);
  }
}
