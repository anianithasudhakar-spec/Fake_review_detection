/* bulk.js — Bulk file upload and analysis page logic */

document.addEventListener("DOMContentLoaded", () => {
  const uploadZone    = document.getElementById("uploadZone");
  const fileInput     = document.getElementById("fileInput");
  const fileInfo      = document.getElementById("fileInfo");
  const fileName      = document.getElementById("fileName");
  const fileSize      = document.getElementById("fileSize");
  const removeFile    = document.getElementById("removeFile");
  const analyzeAllBtn = document.getElementById("analyzeAllBtn");
  const bulkValidation = document.getElementById("bulkValidation");
  const bulkLoading   = document.getElementById("bulkLoading");
  const summaryCard   = document.getElementById("summaryCard");
  const tableCard     = document.getElementById("tableCard");
  const downloadBtn   = document.getElementById("downloadBtn");

  let currentFile     = null;
  let lastResults     = [];

  // ── Drag & Drop ────────────────────────────────────────
  uploadZone.addEventListener("dragover", e => {
    e.preventDefault();
    uploadZone.classList.add("drag-over");
  });
  uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
  uploadZone.addEventListener("drop", e => {
    e.preventDefault();
    uploadZone.classList.remove("drag-over");
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  });

  // ── File chooser ───────────────────────────────────────
  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  // ── Remove file ────────────────────────────────────────
  removeFile.addEventListener("click", () => {
    currentFile = null;
    fileInput.value = "";
    fileInfo.style.display = "none";
    uploadZone.style.display = "flex";
    analyzeAllBtn.disabled = true;
    bulkValidation.textContent = "";
    summaryCard.style.display = "none";
    tableCard.style.display   = "none";
  });

  // ── Handle selected / dropped file ────────────────────
  function handleFile(file) {
    const ext = file.name.split(".").pop().toLowerCase();
    if (!["csv", "txt"].includes(ext)) {
      bulkValidation.textContent = "⚠️ Only .csv or .txt files are accepted.";
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      bulkValidation.textContent = "⚠️ File exceeds the 10 MB limit.";
      return;
    }
    bulkValidation.textContent = "";
    currentFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatBytes(file.size);
    uploadZone.style.display = "none";
    fileInfo.style.display   = "flex";
    analyzeAllBtn.disabled   = false;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  // ── Analyze All button ─────────────────────────────────
  analyzeAllBtn.addEventListener("click", async () => {
    if (!currentFile) {
      bulkValidation.textContent = "⚠️ Please upload a file first.";
      return;
    }

    setLoading(true);
    bulkValidation.textContent = "";

    const form = new FormData();
    form.append("file", currentFile);

    try {
      const resp = await fetch("/api/bulk", { method: "POST", body: form });
      const data = await resp.json();

      if (!resp.ok || data.error) throw new Error(data.error || "Server error.");

      lastResults = data.results || [];
      renderSummary(data);
      renderTable(lastResults);

    } catch (err) {
      bulkValidation.textContent = "❌ " + (err.message || "Network error.");
    } finally {
      setLoading(false);
    }
  });

  // ── Loading state ──────────────────────────────────────
  function setLoading(on) {
    analyzeAllBtn.disabled = on;
    analyzeAllBtn.querySelector(".btn-text").style.display    = on ? "none" : "inline";
    analyzeAllBtn.querySelector(".btn-loading").style.display = on ? "inline" : "none";
    bulkLoading.style.display = on ? "block" : "none";
  }

  // ── Render summary card ────────────────────────────────
  function renderSummary(data) {
    document.getElementById("sumTotal").textContent   = data.total;
    document.getElementById("sumGenuine").textContent = data.genuine_count;
    document.getElementById("sumFake").textContent    = data.fake_count;

    const gPct = data.genuine_pct || 0;
    const fPct = data.fake_pct    || 0;
    document.getElementById("barGenuinePct").textContent = gPct + "% Genuine";
    document.getElementById("barFakePct").textContent    = fPct + "% Fake";
    document.getElementById("summaryBarGenuine").style.width = gPct + "%";
    document.getElementById("summaryBarFake").style.width    = fPct + "%";

    summaryCard.style.display = "block";
    summaryCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ── Render results table ───────────────────────────────
  function renderTable(results) {
    const tbody = document.getElementById("resultsBody");
    if (!results || results.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-state">No results found.</td></tr>`;
    } else {
      tbody.innerHTML = results.map(r => `
        <tr>
          <td>${r.index}</td>
          <td class="preview-cell">
            <div class="preview-text">${escapeHtml(r.preview)}</div>
          </td>
          <td>${verdictBadge(r.verdict)}</td>
          <td class="conf-cell">
            <strong>${r.confidence}%</strong>
            <div class="conf-mini">${r.verdict === "Fake" ? "🚩" : "✅"} ${r.fake_probability}% fake probability</div>
          </td>
        </tr>
      `).join("");
    }
    tableCard.style.display = "block";
  }

  // ── Download CSV ───────────────────────────────────────
  downloadBtn.addEventListener("click", () => {
    if (!lastResults.length) return;
    const header = ["#", "Review Preview", "Verdict", "Confidence (%)", "Fake Probability (%)"];
    const rows   = lastResults.map(r =>
      [r.index, `"${r.preview.replace(/"/g, '""')}"`, r.verdict, r.confidence, r.fake_probability]
    );
    const csv = [header, ...rows].map(row => row.join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement("a");
    a.href     = url;
    a.download = "fake_review_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  });
});
