"use strict";

const $ = (id) => document.getElementById(id);

let currentStirDoc = null;
let currentJobId = null;
let pollTimer = null;

function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function midiToName(midi) {
  const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const m = Math.round(Number(midi));
  const oct = Math.floor(m / 12) - 1;
  return `${names[((m % 12) + 12) % 12]}${oct}`;
}

function statusPillClass(status) {
  if (status === "completed" || status === "pass" || status === "selected" || status === "owned" || status === "public_domain") {
    return "pill-pass";
  }
  if (status === "processing" || status === "pending" || status === "escalated" || status === "licensed") {
    return "pill-warn";
  }
  if (status === "failed" || status === "fail" || status === "rejected_hard" || status === "unverified") {
    return "pill-fail";
  }
  return "pill-muted";
}

// -------- Navigation Tabs --------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b.dataset.tab === target;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const show = panel.id === `tab-${target}`;
      panel.hidden = !show;
      panel.classList.toggle("active", show);
    });
  });
});

// -------- Health & Recent Jobs --------
async function checkHealth() {
  const pill = $("health-pill");
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    pill.className = "pill pill-pass";
    pill.textContent = data.celery_enabled ? "API Online · Celery Worker" : "API Online · Local Worker";
  } catch (err) {
    pill.className = "pill pill-fail";
    pill.textContent = "API Offline";
  }
}

async function refreshJobs() {
  const list = $("jobs-list");
  try {
    const res = await fetch("/api/v1/jobs?limit=20");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const jobs = await res.json();
    if (!jobs.length) {
      list.innerHTML = '<li class="muted-empty">No jobs submitted yet.</li>';
      return;
    }
    list.innerHTML = jobs
      .map((j) => {
        const active = j.job_id === currentJobId ? "active" : "";
        const pct = Math.round((j.progress || 0) * 100);
        return `
          <li class="job-item ${active}" data-job-id="${esc(j.job_id)}" data-status="${esc(j.status)}">
            <div>
              <div class="job-item-title">${esc(j.song_id || "song")}</div>
              <div class="job-item-sub">${esc(j.job_id)} · ${pct}%</div>
            </div>
            <span class="pill ${statusPillClass(j.status)}">${esc(j.status)}</span>
          </li>
        `;
      })
      .join("");

    list.querySelectorAll(".job-item").forEach((el) => {
      el.addEventListener("click", () => {
        const jid = el.dataset.jobId;
        const st = el.dataset.status;
        if (st === "completed") {
          loadJobResult(jid);
        } else {
          startPolling(jid);
        }
      });
    });
  } catch (err) {
    list.innerHTML = `<li class="muted-empty">Failed to load jobs: ${esc(err.message)}</li>`;
  }
}

// -------- Rights Attestation Hint --------
function updateRightsHint() {
  const st = $("rights-status").value;
  const licensor = $("licensor").value.trim();
  const hint = $("rights-hint");
  if (st === "unverified") {
    hint.className = "hint-text warn";
    hint.textContent = "Unverified uploads are blocked by the copyright guard (HTTP 422). Select owned, licensed, or public_domain.";
  } else if (st === "licensed" && !licensor) {
    hint.className = "hint-text warn";
    hint.textContent = "Licensed audio requires a non-empty Licensor / Rights Holder.";
  } else {
    hint.className = "hint-text";
    hint.textContent = "Attestation is recorded into STIR song.rights provenance.";
  }
}

$("rights-status").addEventListener("change", updateRightsHint);
$("licensor").addEventListener("input", updateRightsHint);
updateRightsHint();

// -------- Job Submission & Polling --------
function showFeedback(msg, isError = false) {
  const box = $("job-feedback");
  box.hidden = false;
  box.className = isError ? "feedback error" : "feedback";
  box.textContent = msg;
}

function setProgress(status, progress) {
  $("progress-wrap").hidden = false;
  const pct = Math.round((progress || 0) * 100);
  $("progress-label").textContent = `Status: ${status}`;
  $("progress-pct").textContent = `${pct}%`;
  $("progress-bar").style.width = `${pct}%`;
}

function startPolling(jobId) {
  if (pollTimer) clearInterval(pollTimer);
  currentJobId = jobId;
  const check = async () => {
    try {
      const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const job = await res.json();
      setProgress(job.status, job.progress);
      if (job.status === "completed") {
        clearInterval(pollTimer);
        pollTimer = null;
        await refreshJobs();
        await loadJobResult(jobId);
      } else if (job.status === "failed") {
        clearInterval(pollTimer);
        pollTimer = null;
        showFeedback(`Pipeline failed: ${job.error || "Unknown error"}`, true);
        await refreshJobs();
      }
    } catch (err) {
      clearInterval(pollTimer);
      pollTimer = null;
      showFeedback(`Polling error: ${err.message}`, true);
    }
  };
  check();
  pollTimer = setInterval(check, 900);
}

$("job-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("job-feedback").hidden = true;
  const fileInput = $("audio-file");
  if (!fileInput.files || !fileInput.files[0]) {
    showFeedback("Select an audio file first.", true);
    return;
  }

  const permitted = Array.from(document.querySelectorAll('input[name="permitted_use"]:checked')).map((el) => el.value);
  if (!permitted.length) {
    showFeedback("Select at least one permitted use.", true);
    return;
  }

  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("song_id", $("song-id").value.trim() || "song1");
  fd.append("source_language", $("source-lang").value);
  fd.append("target_language", $("target-lang").value);
  fd.append("tempo_bpm", $("tempo-bpm").value || "100");
  fd.append("f0_tracker", $("f0-tracker").value);
  fd.append("revise_rounds", $("revise-rounds").value || "2");
  fd.append("synthesize", $("synthesize-toggle").checked ? "true" : "false");
  fd.append("allow_passthrough", $("passthrough-toggle").checked ? "true" : "false");
  fd.append("synthesizer", $("synthesizer").value);
  fd.append("rights_status", $("rights-status").value);
  fd.append("licensor", $("licensor").value.trim());
  if ($("license-ref").value.trim()) fd.append("license_ref", $("license-ref").value.trim());
  if ($("voice-consent-ref").value.trim()) fd.append("voice_consent_ref", $("voice-consent-ref").value.trim());
  fd.append("permitted_uses_json", JSON.stringify(permitted));

  const lyricsRaw = $("source-lyrics").value.trim();
  if (lyricsRaw) {
    const lines = lyricsRaw.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    fd.append("source_lyrics_json", JSON.stringify(lines));
  }
  const candsRaw = $("candidates-json").value.trim();
  if (candsRaw) {
    fd.append("candidates_json", candsRaw);
  }

  const btn = $("submit-job-btn");
  btn.disabled = true;
  try {
    const res = await fetch("/api/v1/jobs", { method: "POST", body: fd });
    const body = await res.json();
    if (!res.ok) {
      showFeedback(body.detail || `Upload rejected (HTTP ${res.status})`, true);
      return;
    }
    showFeedback(`Job ${body.job_id} queued.`);
    setProgress(body.status, body.progress);
    await refreshJobs();
    startPolling(body.job_id);
  } catch (err) {
    showFeedback(`Request failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
  }
});

$("refresh-jobs-btn").addEventListener("click", refreshJobs);

// -------- STIR v0.1 Inspector --------
async function loadJobResult(jobId) {
  currentJobId = jobId;
  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}/result`);
  if (!res.ok) {
    showFeedback(`Could not load result for ${jobId}`, true);
    return;
  }
  const doc = await res.json();
  currentStirDoc = doc;
  $("empty-result-card").hidden = true;
  $("result-view").hidden = false;
  renderStirDocument(doc, jobId);
  refreshJobs();
}

function renderStirDocument(doc, jobId) {
  const song = doc.song || {};
  const rights = song.rights || {};
  const prov = (doc.provenance || [])[0] || {};
  const notes = doc.notes || [];
  const phrases = doc.phrases || [];
  const cands = doc.translation_candidates || [];
  const evals = doc.evaluations || [];

  $("res-song-title").textContent = `${song.song_id || "song"} (${song.source_language || "und"})`;
  $("res-meta").textContent = `STIR v${doc.stir_version || "0.1.0"} · Pipeline: ${prov.component || "csi"}`;

  const rBadge = $("res-rights-badge");
  rBadge.className = `pill ${statusPillClass(rights.status)}`;
  rBadge.textContent = `rights: ${rights.status || "unverified"}${rights.licensor ? ` (${rights.licensor})` : ""}`;

  const renderEvals = evals.filter((e) => (e.target_id || "").startsWith("ren"));
  const passCount = renderEvals.filter((e) => e.gate_decision === "pass").length;

  $("res-stats-grid").innerHTML = [
    { label: "Notes", value: notes.length },
    { label: "Phrases", value: phrases.length },
    { label: "Candidates", value: cands.length },
    { label: "Renders", value: (doc.renders || []).length },
    { label: "Pitch Gate", value: renderEvals.length ? `${passCount}/${renderEvals.length} pass` : "N/A" },
  ]
    .map(
      (s) => `
      <div class="stat-card">
        <div class="stat-label">${esc(s.label)}</div>
        <div class="stat-value">${esc(s.value)}</div>
      </div>`
    )
    .join("");

  drawMelodyCanvas(doc);
  renderAudioAndScoreboard(doc, jobId);
  renderTranscriptAndPhrases(doc);
}

function drawMelodyCanvas(doc) {
  const canvas = $("melody-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const notes = doc.notes || [];
  const segs = doc.segments || [];
  const phrases = doc.phrases || [];

  ctx.fillStyle = "#0b0f17";
  ctx.fillRect(0, 0, W, H);

  if (!notes.length) {
    ctx.fillStyle = "#93a4bd";
    ctx.font = "14px sans-serif";
    ctx.fillText("No melody notes extracted.", 24, H / 2);
    return;
  }

  const maxT = Math.max(
    1.0,
    ...notes.map((n) => Number(n.end_seconds || 0)),
    ...segs.map((s) => Number(s.end_seconds || 0))
  );
  const pitches = notes.map((n) => Number(n.pitch_midi || 60));
  const minM = Math.min(...pitches) - 3;
  const maxM = Math.max(...pitches) + 3;
  const spanM = Math.max(6, maxM - minM);

  const padL = 44;
  const padR = 18;
  const padT = 22;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xOf = (t) => padL + (t / maxT) * plotW;
  const yOf = (m) => padT + (1 - (m - minM) / spanM) * plotH;

  // Grid lines
  ctx.strokeStyle = "#1d2738";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#7e91ab";
  ctx.font = "11px monospace";
  for (let m = Math.ceil(minM); m <= Math.floor(maxM); m += 2) {
    const y = yOf(m);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(midiToName(m), 6, y + 4);
  }

  // Phrase brackets
  phrases.forEach((ph, idx) => {
    const x1 = xOf(ph.start_seconds);
    const x2 = xOf(ph.end_seconds);
    ctx.fillStyle = idx % 2 === 0 ? "rgba(45, 212, 191, 0.05)" : "rgba(56, 189, 248, 0.05)";
    ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
    ctx.fillStyle = "#93a4bd";
    ctx.fillText(ph.phrase_id, x1 + 3, padT + 12);
  });

  // Note bars
  const hitBoxes = [];
  notes.forEach((n) => {
    const x = xOf(n.start_seconds);
    const w = Math.max(4, xOf(n.end_seconds) - x);
    const y = yOf(n.pitch_midi) - 5;
    ctx.fillStyle = "#2dd4bf";
    ctx.fillRect(x, y, w, 10);
    hitBoxes.push({ x, y, w, h: 10, note: n });
  });

  // Aligned word segments along bottom strip
  const segY = H - 22;
  segs.forEach((s) => {
    const x = xOf(s.start_seconds);
    const w = Math.max(8, xOf(s.end_seconds) - x);
    ctx.fillStyle = "rgba(245, 158, 11, 0.2)";
    ctx.fillRect(x, segY - 12, w, 16);
    ctx.fillStyle = "#fbbf24";
    ctx.font = "11px sans-serif";
    ctx.fillText(s.text, x + 2, segY);
  });

  canvas.onmousemove = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const sx = (ev.clientX - rect.left) * (W / rect.width);
    const sy = (ev.clientY - rect.top) * (H / rect.height);
    const hit = hitBoxes.find((b) => sx >= b.x && sx <= b.x + b.w && sy >= b.y - 4 && sy <= b.y + b.h + 4);
    if (hit) {
      const n = hit.note;
      $("canvas-hover-info").textContent = `${n.note_id} · ${midiToName(n.pitch_midi)} (${n.pitch_midi}) · ${n.start_seconds}s–${n.end_seconds}s`;
    }
  };
}

function renderAudioAndScoreboard(doc, jobId) {
  const container = $("audio-scoreboard-grid");
  const evalByTarget = {};
  (doc.evaluations || []).forEach((ev) => {
    if (ev.target_id) evalByTarget[ev.target_id] = ev;
  });

  const cards = [];
  (doc.stems || []).forEach((s) => {
    const isLocal = s.uri && !String(s.uri).startsWith("s3://");
    const audioUrl = `/api/v1/jobs/${encodeURIComponent(jobId)}/audio/${encodeURIComponent(s.stem_id)}`;
    cards.push(`
      <div class="audio-card">
        <div class="cand-top">
          <strong>Stem: ${esc(s.kind)} (${esc(s.stem_id)})</strong>
          <span class="pill pill-teal">${esc(s.sample_rate || 16000)} Hz</span>
        </div>
        ${isLocal ? `<audio controls preload="none" src="${audioUrl}"></audio>` : `<div class="mono-note">${esc(s.uri)}</div>`}
      </div>
    `);
  });

  (doc.renders || []).forEach((r) => {
    const ev = evalByTarget[r.render_id];
    const m = (ev && ev.metrics) || {};
    const decision = ev ? ev.gate_decision : null;
    const isLocal = r.uri && !String(r.uri).startsWith("s3://");
    const audioUrl = `/api/v1/jobs/${encodeURIComponent(jobId)}/audio/${encodeURIComponent(r.render_id)}`;
    cards.push(`
      <div class="audio-card">
        <div class="cand-top">
          <strong>Render ${esc(r.render_id)} (${esc(r.synthesizer)})</strong>
          ${decision ? `<span class="pill ${statusPillClass(decision)}">gate: ${esc(decision)}</span>` : ""}
        </div>
        ${isLocal ? `<audio controls preload="none" src="${audioUrl}"></audio>` : `<div class="mono-note">${esc(r.uri)}</div>`}
        ${
          ev
            ? `<div class="metrics-row">
                ${m.f0_rmse_cents !== undefined ? `<span class="metric-chip">F0-RMSE: ${esc(m.f0_rmse_cents)}c</span>` : ""}
                ${m.f0_cents_median !== undefined ? `<span class="metric-chip">Median: ${esc(m.f0_cents_median)}c</span>` : ""}
                ${m.rpa !== undefined ? `<span class="metric-chip">RPA: ${esc((m.rpa * 100).toFixed(1))}%</span>` : ""}
                ${m.octave_error_rate !== undefined ? `<span class="metric-chip">OctErr: ${esc((m.octave_error_rate * 100).toFixed(1))}%</span>` : ""}
              </div>`
            : ""
        }
      </div>
    `);
  });

  container.innerHTML = cards.length ? cards.join("") : '<p class="muted-empty">No audio stems or synthesized renders attached.</p>';
}

function renderTranscriptAndPhrases(doc) {
  const tBox = $("transcript-box");
  if (doc.transcript && doc.transcript.text) {
    tBox.hidden = false;
    const conf = doc.transcript.asr_confidence != null ? `${Math.round(doc.transcript.asr_confidence * 100)}%` : "N/A";
    tBox.innerHTML = `<strong>ASR Transcript (${esc(doc.transcript.language)} · conf ${esc(conf)}):</strong> ${esc(doc.transcript.text)}`;
  } else {
    tBox.hidden = true;
  }

  const seqByCand = {};
  (doc.phonetic_sequences || []).forEach((seq) => {
    seqByCand[seq.candidate_id] = seq;
  });

  const candsByPhrase = {};
  (doc.translation_candidates || []).forEach((c) => {
    (candsByPhrase[c.phrase_id] = candsByPhrase[c.phrase_id] || []).push(c);
  });

  const container = $("phrases-container");
  const phrases = doc.phrases || [];
  if (!phrases.length) {
    container.innerHTML = '<p class="muted-empty">No phrases detected.</p>';
    return;
  }

  container.innerHTML = phrases
    .map((ph) => {
      const list = candsByPhrase[ph.phrase_id] || [];
      const rows = list.length
        ? list
            .map((c) => {
              const sc = c.scores || {};
              const seq = seqByCand[c.candidate_id];
              const ipaStr = seq ? seq.phonemes.map((p) => p.ipa).join(" ") : "";
              const scoreChips = Object.entries(sc)
                .filter(([, v]) => v !== null && v !== undefined)
                .map(([k, v]) => `<span class="metric-chip">${esc(k)}: ${Number(v).toFixed(2)}</span>`)
                .join("");
              const rej = (c.rejection_reasons || []).length
                ? `<span class="mono-note">rejected: ${esc(c.rejection_reasons.join(", "))}</span>`
                : "";
              return `
                <div class="cand-row">
                  <div class="cand-top">
                    <span class="cand-text">${esc(c.text)}</span>
                    <span class="pill ${statusPillClass(c.status)}">${esc(c.status)}</span>
                  </div>
                  ${scoreChips ? `<div class="metrics-row">${scoreChips}</div>` : ""}
                  ${rej}
                  ${ipaStr ? `<div class="ipa-line">IPA: /${esc(ipaStr)}/</div>` : ""}
                </div>
              `;
            })
            .join("")
        : '<p class="muted-empty">No candidates supplied or generated (set ANTHROPIC_API_KEY or pass custom candidates).</p>';

      return `
        <div class="phrase-card">
          <div class="phrase-head">
            <strong>${esc(ph.phrase_id)} · ${esc(ph.start_seconds)}s – ${esc(ph.end_seconds)}s</strong>
            <span class="badge">${(ph.note_ids || []).length} notes</span>
          </div>
          ${rows}
        </div>
      `;
    })
    .join("");
}

$("download-stir-btn").addEventListener("click", () => {
  if (!currentStirDoc) return;
  const blob = new Blob([JSON.stringify(currentStirDoc, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${(currentStirDoc.song && currentStirDoc.song.song_id) || "csi"}_stir.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});

// -------- Tab 2: MLCE Workbench --------
$("wb-load-example").addEventListener("click", () => {
  $("wb-src-lang").value = "en";
  $("wb-tgt-lang").value = "es";
  $("wb-durs").value = "0.4, 0.4, 0.4, 0.4, 0.4";
  $("wb-pitches").value = "60, 62, 64, 65, 67";
  $("wb-budget").value = "5";
  $("wb-concepts").value = "";
  $("wb-negated").checked = false;
  $("wb-candidates").value = "Te quiero mucho\nthe love of my life\nSiempre te amaré hoy\nCanto en la noche";
});

$("wb-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("wb-error").hidden = true;

  const durs = $("wb-durs").value.split(",").map((x) => parseFloat(x.trim())).filter((n) => !Number.isNaN(n) && n > 0);
  const pitches = $("wb-pitches").value.split(",").map((x) => parseFloat(x.trim())).filter((n) => !Number.isNaN(n));
  const candidates = $("wb-candidates").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  const concepts = $("wb-concepts").value.split(",").map((s) => s.trim()).filter(Boolean);

  if (!durs.length || !candidates.length) {
    $("wb-error").hidden = false;
    $("wb-error").textContent = "Provide valid note durations and at least one candidate line.";
    return;
  }

  const item = {
    id: "p001",
    lang: $("wb-tgt-lang").value,
    durs,
    budget: parseInt($("wb-budget").value || String(durs.length), 10),
    required_concepts: concepts,
    source_negated: $("wb-negated").checked,
    candidates,
  };
  if (pitches.length === durs.length) item.pitches = pitches;

  try {
    const res = await fetch("/api/v1/mlce/rank", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        song_id: "workbench",
        source_language: $("wb-src-lang").value,
        items: [item],
        emit_stir: $("wb-emit-stir").checked,
      }),
    });
    const body = await res.json();
    if (!res.ok) {
      $("wb-error").hidden = false;
      $("wb-error").textContent = body.detail || `HTTP ${res.status}`;
      return;
    }
    const r = body.results[0];
    const badge = $("wb-escalate-badge");
    badge.className = `pill ${r.escalate ? "pill-warn" : "pill-pass"}`;
    badge.textContent = r.escalate ? `Escalate (${r.escalation_reasons.join(", ")})` : `Selected: ${r.selected || "none"}`;

    $("wb-results").innerHTML = r.records
      .map((rec) => {
        const chips = Object.entries(rec.scores || {})
          .filter(([, v]) => v !== null && v !== undefined)
          .map(([k, v]) => `<span class="metric-chip">${esc(k)}: ${Number(v).toFixed(2)}</span>`)
          .join("");
        const reasons = (rec.reasons || []).length
          ? `<span class="mono-note">filters: ${esc(rec.reasons.join(", "))}</span>`
          : "";
        return `
          <div class="phrase-card">
            <div class="cand-top">
              <span class="cand-text">${esc(rec.text)}</span>
              <span class="pill ${statusPillClass(rec.status)}">${esc(rec.status)}</span>
            </div>
            ${chips ? `<div class="metrics-row" style="margin-top:0.45rem;">${chips}</div>` : ""}
            ${reasons ? `<div style="margin-top:0.35rem;">${reasons}</div>` : ""}
          </div>
        `;
      })
      .join("");

    if (body.stir) {
      $("wb-stir-details").hidden = false;
      $("wb-stir-pre").textContent = JSON.stringify(body.stir, null, 2);
    } else {
      $("wb-stir-details").hidden = true;
    }
  } catch (err) {
    $("wb-error").hidden = false;
    $("wb-error").textContent = err.message;
  }
});

// Init
checkHealth();
refreshJobs();
