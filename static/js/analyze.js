/* analyze.js — Single review analysis page logic */

document.addEventListener("DOMContentLoaded", () => {
  const reviewText    = document.getElementById("reviewText");
  const charCount     = document.getElementById("charCount");
  const analyzeBtn    = document.getElementById("analyzeBtn");
  const clearBtn      = document.getElementById("clearBtn");
  const validationMsg = document.getElementById("validationMsg");
  const loadingState  = document.getElementById("loadingState");
  const resultCard    = document.getElementById("resultCard");

  // ── Character counter ──────────────────────────────────
  reviewText.addEventListener("input", () => {
    charCount.textContent = reviewText.value.length;
    validationMsg.textContent = "";
  });

  // ── Clear button ───────────────────────────────────────
  clearBtn.addEventListener("click", () => {
    reviewText.value = "";
    charCount.textContent = "0";
    validationMsg.textContent = "";
    resultCard.style.display = "none";
    loadingState.style.display = "none";
  });

  // ── Analyze button ─────────────────────────────────────
  analyzeBtn.addEventListener("click", () => runAnalysis());

  // ── Keyboard shortcut: Ctrl/Cmd+Enter ─────────────────
  reviewText.addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runAnalysis();
  });

  // ── Core analysis function ─────────────────────────────
  async function runAnalysis() {
    const text     = reviewText.value.trim();
    const category = document.getElementById("category").value;

    // Validate
    if (!text) {
      validationMsg.textContent = "⚠️ Please paste a review before analyzing.";
      reviewText.focus();
      return;
    }
    if (text.split(/\s+/).length < 3) {
      validationMsg.textContent = "⚠️ Review is too short. Please enter at least 3 words.";
      return;
    }
    validationMsg.textContent = "";

    // Show loading
    setLoading(true);

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review: text, category })
      });

      const data = await resp.json();

      if (!resp.ok || data.error) {
        throw new Error(data.error || "Server error. Please try again.");
      }

      renderResult(data, text);

    } catch (err) {
      validationMsg.textContent = "❌ " + (err.message || "Network error. Is the server running?");
    } finally {
      setLoading(false);
    }
  }

  // ── Loading state toggle ───────────────────────────────
  function setLoading(on) {
    analyzeBtn.disabled = on;
    analyzeBtn.querySelector(".btn-text").style.display    = on ? "none" : "inline";
    analyzeBtn.querySelector(".btn-loading").style.display = on ? "inline" : "none";
    loadingState.style.display  = on ? "block" : "none";
    resultCard.style.display    = on ? "none"  : (resultCard._hasData ? "block" : "none");
  }

  // ── Render result into the result card ────────────────
  function renderResult(data, originalText) {
    const { verdict, confidence, fake_probability, genuine_probability,
            reasons, suspicious_words } = data;

    const isFake = verdict === "Fake";

    // Top border colour
    resultCard.className = "card result-card " + (isFake ? "fake" : "genuine");

    // Verdict icon & label
    document.getElementById("verdictIcon").textContent   = isFake ? "🚩" : "✅";
    const lbl = document.getElementById("verdictLabel");
    lbl.textContent  = verdict.toUpperCase();
    lbl.className    = "verdict-label " + (isFake ? "fake-text" : "genuine-text");

    // Confidence
    document.getElementById("confidenceValue").textContent = confidence + "%";
    const bar = document.getElementById("confidenceBar");
    bar.style.width = confidence + "%";
    bar.className   = "progress-bar " + (isFake ? "fake" : "genuine");

    // Probability row
    document.getElementById("probGenuine").textContent = "✅ Genuine: " + genuine_probability + "%";
    document.getElementById("probFake").textContent    = "🚩 Fake: "    + fake_probability    + "%";

    // Highlighted review
    const suspWords = suspicious_words || [];
    document.getElementById("reviewHighlighted").innerHTML =
      highlightWords(originalText, suspWords);

    // Why-flagged reasons
    const flagSection  = document.getElementById("flagSection");
    const reasonsList  = document.getElementById("reasonsList");
    if (isFake && reasons && reasons.length > 0) {
      reasonsList.innerHTML = reasons
        .map(r => `<li>${escapeHtml(r)}</li>`)
        .join("");
      flagSection.style.display = "block";
    } else {
      flagSection.style.display = "none";
    }

    // Suspicious word tags
    const suspSection = document.getElementById("suspiciousSection");
    const suspTags    = document.getElementById("suspiciousTags");
    if (suspWords.length > 0) {
      suspTags.innerHTML = suspWords
        .map(w => `<span class="tag">🔴 ${escapeHtml(w)}</span>`)
        .join("");
      suspSection.style.display = "block";
    } else {
      suspSection.style.display = "none";
    }

    // Show card
    resultCard._hasData     = true;
    resultCard.style.display = "block";
    resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }
});
