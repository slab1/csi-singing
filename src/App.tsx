import React, { useState, useEffect, useRef } from 'react';
import { RefreshCw, Download, Play, Music, Sparkles, CheckCircle2, AlertTriangle, ShieldCheck } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState<'studio' | 'workbench' | 'clips'>('studio');
  const [healthStatus, setHealthStatus] = useState<{ online: boolean; text: string; demo?: boolean; caps?: string }>({ online: false, text: 'Checking API…' });
  const [jobs, setJobs] = useState<any[]>([]);
  const [currentJobId, setCurrentJobId] = useState<string | null>(null);
  const [currentStirDoc, setCurrentStirDoc] = useState<any | null>(null);

  // Job Form State
  const [songId, setSongId] = useState('song1');
  const [tempoBpm, setTempoBpm] = useState('110');
  const [sourceLang, setSourceLang] = useState('en');
  const [targetLang, setTargetLang] = useState('es');
  const [rightsStatus, setRightsStatus] = useState('owned');
  const [licensor, setLicensor] = useState('');
  const [licenseRef, setLicenseRef] = useState('');
  const [voiceConsentRef, setVoiceConsentRef] = useState('');
  const [permittedUses, setPermittedUses] = useState<string[]>(['research']);
  const [f0Tracker, setF0Tracker] = useState('auto');
  const [reviseRounds, setReviseRounds] = useState('2');
  const [synthesizer, setSynthesizer] = useState('auto');
  const [runSynthesize, setRunSynthesize] = useState(true);
  const [allowPassthrough, setAllowPassthrough] = useState(true);
  const [sourceLyrics, setSourceLyrics] = useState('');
  const [candidatesJson, setCandidatesJson] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [jobFeedback, setJobFeedback] = useState<{ msg: string; error?: boolean } | null>(null);
  const [progressState, setProgressState] = useState<{ status: string; progress: number } | null>(null);
  const pollTimerRef = useRef<any>(null);

  // MLCE Workbench State
  const [wbSrcLang, setWbSrcLang] = useState('en');
  const [wbTgtLang, setWbTgtLang] = useState('es');
  const [wbDurs, setWbDurs] = useState('0.4, 0.4, 0.4, 0.4, 0.4');
  const [wbPitches, setWbPitches] = useState('60, 62, 64, 65, 67');
  const [wbBudget, setWbBudget] = useState('5');
  const [wbConcepts, setWbConcepts] = useState('');
  const [wbNegated, setWbNegated] = useState(false);
  const [wbCandidates, setWbCandidates] = useState('Te quiero mucho\nthe love of my life\nSiempre te amaré hoy\nCanto en la noche');
  const [wbEmitStir, setWbEmitStir] = useState(true);
  const [wbResult, setWbResult] = useState<any | null>(null);
  const [wbError, setWbError] = useState<string | null>(null);

  const melodyCanvasRef = useRef<HTMLCanvasElement>(null);
  const [canvasHoverInfo, setCanvasHoverInfo] = useState<string>('Hover over notes on piano roll');

  useEffect(() => {
    checkHealth();
    refreshJobs();
  }, []);

  async function checkHealth() {
    try {
      const res = await fetch('/health');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.mode === 'demo') {
        setHealthStatus({ online: true, demo: true, text: 'Demo data · Python pipeline not running' });
      } else {
        const c = data.capabilities || {};
        setHealthStatus({
          online: true,
          text: data.celery_enabled ? 'Live pipeline · Celery worker' : 'Live pipeline · Local worker',
          caps: c.synthesizer ? `ASR: ${c.asr} · Synth: ${c.synthesizer} · Separation: ${c.separation}` : undefined
        });
      }
    } catch {
      setHealthStatus({ online: false, text: 'API Offline' });
    }
  }

  async function refreshJobs() {
    try {
      const res = await fetch('/api/v1/jobs?limit=20');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const list = await res.json();
      setJobs(list);
    } catch (err: any) {
      console.error('Failed to load jobs:', err);
    }
  }

  function midiToName(midi: number) {
    const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    const m = Math.round(Number(midi));
    const oct = Math.floor(m / 12) - 1;
    return `${names[((m % 12) + 12) % 12]}${oct}`;
  }

  function statusPillClass(status: string) {
    if (["completed", "pass", "selected", "owned", "public_domain"].includes(status)) {
      return "pill-pass";
    }
    if (["processing", "pending", "escalated", "licensed"].includes(status)) {
      return "pill-warn";
    }
    if (["failed", "fail", "rejected_hard", "unverified"].includes(status)) {
      return "pill-fail";
    }
    return "pill-muted";
  }

  // ---- Clip library ----
  type Clip = { id: string; title: string; language: string; lyrics: string[]; duration_s: number;
    rights: { status: string; licensor: string; license_ref?: string | null }; source_url?: string | null };
  const [clips, setClips] = useState<Clip[]>([]);
  const [clipsMsg, setClipsMsg] = useState<{ msg: string; error?: boolean } | null>(null);
  const [selectedClipId, setSelectedClipId] = useState('');
  const [clipMode, setClipMode] = useState<'url' | 'upload'>('url');
  const [clipBusy, setClipBusy] = useState(false);
  const [cf, setCf] = useState({ url: '', title: '', language: 'es', lyrics: '', rights_status: 'public_domain', licensor: '', license_ref: '' });
  const clipFileRef = useRef<HTMLInputElement>(null);
  const selectedClip = clips.find(c => c.id === selectedClipId) || null;

  async function loadClips() {
    try {
      const res = await fetch('/api/v1/clips');
      const body = await res.json();
      if (!res.ok) { setClipsMsg({ msg: body.detail || `HTTP ${res.status}`, error: true }); return; }
      setClips(body);
    } catch (e: any) { setClipsMsg({ msg: `Could not load clips: ${e.message}`, error: true }); }
  }
  useEffect(() => { loadClips(); }, []);

  async function addClip(e: React.FormEvent) {
    e.preventDefault();
    setClipsMsg(null);
    setClipBusy(true);
    try {
      let res: Response;
      if (clipMode === 'url') {
        res = await fetch('/api/v1/clips/from-url', { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...cf, license_ref: cf.license_ref || null }) });
      } else {
        const file = clipFileRef.current?.files?.[0];
        if (!file) { setClipsMsg({ msg: 'Choose an audio file.', error: true }); return; }
        const fd = new FormData();
        fd.append('file', file);
        (['title', 'language', 'lyrics', 'rights_status', 'licensor'] as const).forEach(k => fd.append(k, cf[k]));
        if (cf.license_ref) fd.append('license_ref', cf.license_ref);
        res = await fetch('/api/v1/clips', { method: 'POST', body: fd });
      }
      const body = await res.json();
      if (!res.ok) { setClipsMsg({ msg: body.detail || `Rejected (HTTP ${res.status})`, error: true }); return; }
      setClipsMsg({ msg: `Added "${body.title}" (${body.duration_s}s).` });
      setCf({ ...cf, url: '', title: '', lyrics: '' });
      if (clipFileRef.current) clipFileRef.current.value = '';
      loadClips();
    } catch (err: any) {
      setClipsMsg({ msg: `Request failed: ${err.message}`, error: true });
    } finally { setClipBusy(false); }
  }

  async function removeClip(id: string) {
    if (!window.confirm('Delete this clip from the library?')) return;
    await fetch(`/api/v1/clips/${id}`, { method: 'DELETE' });
    if (selectedClipId === id) setSelectedClipId('');
    loadClips();
  }

  function useClip(c: Clip) {
    setSelectedClipId(c.id);
    setSourceLang(c.language);
    setSongId(c.title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 40) || 'clip');
    setActiveTab('studio');
  }

  async function handleJobSubmit(e: React.FormEvent) {
    e.preventDefault();
    setJobFeedback(null);

    const file = fileInputRef.current?.files?.[0];
    if (!file && !selectedClip) {
      setJobFeedback({ msg: 'Select an audio file or a library clip first.', error: true });
      return;
    }
    if (!permittedUses.length) {
      setJobFeedback({ msg: 'Select at least one permitted use.', error: true });
      return;
    }

    const fd = new FormData();
    if (selectedClip) fd.append('clip_id', selectedClip.id);
    else if (file) fd.append('file', file);
    fd.append('song_id', songId.trim() || 'song1');
    fd.append('source_language', sourceLang);
    fd.append('target_language', targetLang);
    fd.append('tempo_bpm', tempoBpm || '100');
    fd.append('f0_tracker', f0Tracker);
    fd.append('revise_rounds', reviseRounds || '2');
    fd.append('synthesize', runSynthesize ? 'true' : 'false');
    fd.append('allow_passthrough', allowPassthrough ? 'true' : 'false');
    fd.append('synthesizer', synthesizer);
    fd.append('rights_status', rightsStatus);
    fd.append('licensor', licensor.trim());
    if (licenseRef.trim()) fd.append('license_ref', licenseRef.trim());
    if (voiceConsentRef.trim()) fd.append('voice_consent_ref', voiceConsentRef.trim());
    fd.append('permitted_uses_json', JSON.stringify(permittedUses));

    if (sourceLyrics.trim()) {
      const lines = sourceLyrics.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
      fd.append('source_lyrics_json', JSON.stringify(lines));
    }
    if (candidatesJson.trim()) {
      fd.append('candidates_json', candidatesJson.trim());
    }

    try {
      const res = await fetch('/api/v1/jobs', { method: 'POST', body: fd });
      const body = await res.json();
      if (!res.ok) {
        setJobFeedback({ msg: body.detail || `Upload rejected (HTTP ${res.status})`, error: true });
        return;
      }
      setJobFeedback({ msg: `Job ${body.job_id} queued.` });
      setProgressState({ status: body.status, progress: body.progress });
      refreshJobs();
      startPolling(body.job_id);
    } catch (err: any) {
      setJobFeedback({ msg: `Request failed: ${err.message}`, error: true });
    }
  }

  function startPolling(jobId: string) {
    if (pollTimerRef.current) clearInterval(pollTimerRef.current);
    setCurrentJobId(jobId);

    const check = async () => {
      try {
        const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const job = await res.json();
        setProgressState({ status: job.status, progress: job.progress });
        if (job.status === 'completed') {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
          refreshJobs();
          loadJobResult(jobId);
        } else if (job.status === 'failed') {
          clearInterval(pollTimerRef.current);
          pollTimerRef.current = null;
          setJobFeedback({ msg: `Pipeline failed: ${job.error || 'Unknown error'}`, error: true });
          refreshJobs();
        }
      } catch (err: any) {
        clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
        setJobFeedback({ msg: `Polling error: ${err.message}`, error: true });
      }
    };

    check();
    pollTimerRef.current = setInterval(check, 900);
  }

  async function loadJobResult(jobId: string) {
    setCurrentJobId(jobId);
    try {
      const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}/result`);
      if (!res.ok) throw new Error(`Could not load result`);
      const doc = await res.json();
      setCurrentStirDoc(doc);
      setTimeout(() => drawMelodyCanvas(doc), 50);
    } catch (err: any) {
      setJobFeedback({ msg: err.message, error: true });
    }
  }

  function drawMelodyCanvas(doc: any) {
    const canvas = melodyCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const notes = doc.notes || [];
    const segs = doc.segments || [];
    const phrases = doc.phrases || [];

    ctx.fillStyle = '#0b0f17';
    ctx.fillRect(0, 0, W, H);

    if (!notes.length) {
      ctx.fillStyle = '#93a4bd';
      ctx.font = '14px sans-serif';
      ctx.fillText('No melody notes extracted.', 24, H / 2);
      return;
    }

    const maxT = Math.max(1.0, ...notes.map((n: any) => Number(n.end_seconds || 0)), ...segs.map((s: any) => Number(s.end_seconds || 0)));
    const pitches = notes.map((n: any) => Number(n.pitch_midi || 60));
    const minM = Math.min(...pitches) - 3;
    const maxM = Math.max(...pitches) + 3;
    const spanM = Math.max(6, maxM - minM);

    const padL = 44;
    const padR = 18;
    const padT = 22;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const xOf = (t: number) => padL + (t / maxT) * plotW;
    const yOf = (m: number) => padT + (1 - (m - minM) / spanM) * plotH;

    // Grid lines
    ctx.strokeStyle = '#1d2738';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#7e91ab';
    ctx.font = '11px monospace';
    for (let m = Math.ceil(minM); m <= Math.floor(maxM); m += 2) {
      const y = yOf(m);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      ctx.fillText(midiToName(m), 6, y + 4);
    }

    // Phrase brackets
    phrases.forEach((ph: any, idx: number) => {
      const x1 = xOf(ph.start_seconds);
      const x2 = xOf(ph.end_seconds);
      ctx.fillStyle = idx % 2 === 0 ? 'rgba(45, 212, 191, 0.05)' : 'rgba(56, 189, 248, 0.05)';
      ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
      ctx.fillStyle = '#93a4bd';
      ctx.fillText(ph.phrase_id, x1 + 3, padT + 12);
    });

    // Note bars
    const hitBoxes: any[] = [];
    notes.forEach((n: any) => {
      const x = xOf(n.start_seconds);
      const w = Math.max(4, xOf(n.end_seconds) - x);
      const y = yOf(n.pitch_midi) - 5;
      ctx.fillStyle = '#2dd4bf';
      ctx.fillRect(x, y, w, 10);
      hitBoxes.push({ x, y, w, h: 10, note: n });
    });

    // Aligned word segments
    const segY = H - 22;
    segs.forEach((s: any) => {
      const x = xOf(s.start_seconds);
      const w = Math.max(8, xOf(s.end_seconds) - x);
      ctx.fillStyle = 'rgba(245, 158, 11, 0.2)';
      ctx.fillRect(x, segY - 12, w, 16);
      ctx.fillStyle = '#fbbf24';
      ctx.font = '11px sans-serif';
      ctx.fillText(s.text, x + 2, segY);
    });

    canvas.onmousemove = (ev: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      const sx = (ev.clientX - rect.left) * (W / rect.width);
      const sy = (ev.clientY - rect.top) * (H / rect.height);
      const hit = hitBoxes.find((b) => sx >= b.x && sx <= b.x + b.w && sy >= b.y - 4 && sy <= b.y + b.h + 4);
      if (hit) {
        const n = hit.note;
        setCanvasHoverInfo(`${n.note_id} · ${midiToName(n.pitch_midi)} (${n.pitch_midi}) · ${n.start_seconds}s–${n.end_seconds}s`);
      }
    };
  }

  async function handleWbSubmit(e: React.FormEvent) {
    e.preventDefault();
    setWbError(null);
    const durs = wbDurs.split(',').map((x) => parseFloat(x.trim())).filter((n) => !Number.isNaN(n) && n > 0);
    const pitches = wbPitches.split(',').map((x) => parseFloat(x.trim())).filter((n) => !Number.isNaN(n));
    const candidates = wbCandidates.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    const concepts = wbConcepts.split(',').map((s) => s.trim()).filter(Boolean);

    if (!durs.length || !candidates.length) {
      setWbError('Provide valid note durations and at least one candidate line.');
      return;
    }

    const item: any = {
      id: 'p001',
      lang: wbTgtLang,
      durs,
      budget: parseInt(wbBudget || String(durs.length), 10),
      required_concepts: concepts,
      source_negated: wbNegated,
      candidates,
    };
    if (pitches.length === durs.length) item.pitches = pitches;

    try {
      const res = await fetch('/api/v1/mlce/rank', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          song_id: 'workbench',
          source_language: wbSrcLang,
          items: [item],
          emit_stir: wbEmitStir,
        }),
      });
      const body = await res.json();
      if (!res.ok) {
        setWbError(body.detail || `HTTP ${res.status}`);
        return;
      }
      setWbResult(body);
    } catch (err: any) {
      setWbError(err.message);
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">CSI</div>
          <div>
            <h1>CSI Studio</h1>
            <p className="subtitle">Cross-Lingual Singing Translation · STIR v0.1 &amp; MLCE v1</p>
          </div>
        </div>
        <nav className="nav-tabs" role="tablist">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'studio' ? 'active' : ''}`}
            onClick={() => setActiveTab('studio')}
          >
            Audio Pipeline Studio
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'workbench' ? 'active' : ''}`}
            onClick={() => setActiveTab('workbench')}
          >
            MLCE Lyric Workbench
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === 'clips' ? 'active' : ''}`}
            onClick={() => { setActiveTab('clips'); loadClips(); }}
          >
            Clip Library
          </button>
        </nav>
        <div className="status-cluster">
          <span className={`pill ${!healthStatus.online ? 'pill-fail' : healthStatus.demo ? 'pill-warn' : 'pill-pass'}`}
                title={healthStatus.demo ? 'Start the real backend with: csi-serve. Results shown are canned demo data.' : healthStatus.caps}>
            {healthStatus.text}
          </span>
          {healthStatus.caps && <span className="pill pill-muted">{healthStatus.caps}</span>}
        </div>
      </header>

      <main className="container">
        {/* TAB 1: AUDIO PIPELINE STUDIO */}
        <section id="tab-studio" className={`tab-panel ${activeTab === 'studio' ? 'active' : ''}`} hidden={activeTab !== 'studio'}>
          <div className="studio-grid">
            {/* SIDEBAR: UPLOAD & JOBS */}
            <aside className="sidebar-col">
              <div className="card">
                <div className="card-header">
                  <h2>New Translation Job</h2>
                  <span className="badge">Modules 1–7</span>
                </div>
                <form onSubmit={handleJobSubmit} className="form-stack">
                  <div className="field">
                    <label>Vocal or Song Mix Audio (.wav, .mp3, .flac)</label>
                    {selectedClip ? (
                      <div className="pill pill-pass" style={{ display: 'flex', justifyContent: 'space-between', gap: 8, whiteSpace: 'normal' }}>
                        <span>Library clip: <strong>{selectedClip.title}</strong> ({selectedClip.duration_s}s, {selectedClip.rights.status}); its rights and lyrics apply</span>
                        <button type="button" className="btn-secondary" onClick={() => setSelectedClipId('')}>Use a file instead</button>
                      </div>
                    ) : (
                      <input ref={fileInputRef} type="file" accept="audio/*" required />
                    )}
                  </div>

                  <div className="row-2">
                    <div className="field">
                      <label>Song ID</label>
                      <input type="text" value={songId} onChange={(e) => setSongId(e.target.value)} required />
                    </div>
                    <div className="field">
                      <label>Tempo (BPM)</label>
                      <input type="number" step="0.5" min="30" max="300" value={tempoBpm} onChange={(e) => setTempoBpm(e.target.value)} />
                    </div>
                  </div>

                  <div className="row-2">
                    <div className="field">
                      <label>Source Language</label>
                      <select value={sourceLang} onChange={(e) => setSourceLang(e.target.value)}>
                        <option value="en">English (en)</option>
                        <option value="es">Spanish (es)</option>
                      </select>
                    </div>
                    <div className="field">
                      <label>Target Language</label>
                      <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)}>
                        <option value="es">Spanish (es)</option>
                        <option value="en">English (en)</option>
                      </select>
                    </div>
                  </div>

                  <fieldset className="rights-box">
                    <legend>Rights Attestation (Required)</legend>
                    <div className="field">
                      <label>Rights Status</label>
                      <select value={rightsStatus} onChange={(e) => setRightsStatus(e.target.value)}>
                        <option value="owned">Owned (original / master owner)</option>
                        <option value="licensed">Licensed (third-party clearance)</option>
                        <option value="public_domain">Public Domain</option>
                        <option value="unverified">Unverified (blocked when enforcement enabled)</option>
                      </select>
                    </div>
                    <div className="row-2">
                      <div className="field">
                        <label>Licensor / Rights Holder</label>
                        <input type="text" placeholder="Artist or label name" value={licensor} onChange={(e) => setLicensor(e.target.value)} />
                      </div>
                      <div className="field">
                        <label>License Ref (optional)</label>
                        <input type="text" placeholder="Contract / CC-BY ID" value={licenseRef} onChange={(e) => setLicenseRef(e.target.value)} />
                      </div>
                    </div>
                    <div className="field">
                      <label>Voice Consent Ref (optional)</label>
                      <input type="text" placeholder="Singer consent ID" value={voiceConsentRef} onChange={(e) => setVoiceConsentRef(e.target.value)} />
                    </div>
                    <div className="field">
                      <span className="field-label">Permitted Uses</span>
                      <div className="check-row">
                        <label><input type="checkbox" checked={permittedUses.includes('research')} onChange={(e) => {
                          if (e.target.checked) setPermittedUses([...permittedUses, 'research']);
                          else setPermittedUses(permittedUses.filter(u => u !== 'research'));
                        }} /> Research</label>
                        <label><input type="checkbox" checked={permittedUses.includes('internal_demo')} onChange={(e) => {
                          if (e.target.checked) setPermittedUses([...permittedUses, 'internal_demo']);
                          else setPermittedUses(permittedUses.filter(u => u !== 'internal_demo'));
                        }} /> Internal Demo</label>
                        <label><input type="checkbox" checked={permittedUses.includes('commercial_release')} onChange={(e) => {
                          if (e.target.checked) setPermittedUses([...permittedUses, 'commercial_release']);
                          else setPermittedUses(permittedUses.filter(u => u !== 'commercial_release'));
                        }} /> Commercial</label>
                      </div>
                    </div>
                    {rightsStatus === 'unverified' && (
                      <p className="hint-text warn text-red-400 text-xs mt-1">Unverified uploads are blocked by copyright guard (HTTP 422).</p>
                    )}
                  </fieldset>

                  <details className="advanced-box">
                    <summary>Pipeline &amp; Synthesis Options</summary>
                    <div className="form-stack" style={{ marginTop: '0.75rem' }}>
                      <div className="row-2">
                        <div className="field">
                          <label>F0 Tracker</label>
                          <select value={f0Tracker} onChange={(e) => setF0Tracker(e.target.value)}>
                            <option value="auto">Auto (RMVPE/CREPE -&gt; YIN)</option>
                            <option value="rmvpe">RMVPE</option>
                            <option value="crepe">CREPE</option>
                            <option value="yin">YIN (baseline)</option>
                          </select>
                        </div>
                        <div className="field">
                          <label>REFFLY Revise Rounds</label>
                          <input type="number" min="0" max="5" value={reviseRounds} onChange={(e) => setReviseRounds(e.target.value)} />
                        </div>
                      </div>

                      <div className="row-2">
                        <div className="field">
                          <label>Synthesizer Backend</label>
                          <select value={synthesizer} onChange={(e) => setSynthesizer(e.target.value)}>
                            <option value="auto">Auto (SoulX -&gt; YingMusic -&gt; Dev)</option>
                            <option value="soulx">SoulX-Singer</option>
                            <option value="yingmusic">YingMusic-Singer</option>
                            <option value="dev">SineFormant Dev</option>
                          </select>
                        </div>
                        <div className="field checkbox-align">
                          <label><input type="checkbox" checked={runSynthesize} onChange={(e) => setRunSynthesize(e.target.checked)} /> Run Synthesis &amp; Mix</label>
                          <label><input type="checkbox" checked={allowPassthrough} onChange={(e) => setAllowPassthrough(e.target.checked)} /> Allow Solo-Vocal Passthrough</label>
                        </div>
                      </div>

                      <div className="field">
                        <label>Source Lyrics Override (one phrase per line, optional)</label>
                        <textarea rows={2} placeholder="Leave blank to auto-populate from WhisperX alignment" value={sourceLyrics} onChange={(e) => setSourceLyrics(e.target.value)} />
                      </div>
                      <div className="field">
                        <label>Custom Candidates JSON (optional)</label>
                        <textarea rows={2} placeholder='{"*": ["Te quiero hoy", "Mi corazón"]}' value={candidatesJson} onChange={(e) => setCandidatesJson(e.target.value)} />
                      </div>
                    </div>
                  </details>

                  <button type="submit" className="btn-primary">Run Translation Pipeline</button>
                  {jobFeedback && (
                    <div className={`feedback ${jobFeedback.error ? 'error' : ''}`}>{jobFeedback.msg}</div>
                  )}
                  {progressState && (
                    <div className="progress-wrap">
                      <div className="progress-meta">
                        <span>Status: {progressState.status}</span>
                        <span>{Math.round(progressState.progress * 100)}%</span>
                      </div>
                      <div className="progress-track">
                        <div className="progress-bar" style={{ width: `${progressState.progress * 100}%` }}></div>
                      </div>
                    </div>
                  )}
                </form>
              </div>

              <div className="card">
                <div className="card-header">
                  <h2>Recent Jobs</h2>
                  <button type="button" className="btn-ghost btn-sm" onClick={refreshJobs}><RefreshCw size={14} /></button>
                </div>
                <ul className="jobs-list">
                  {!jobs.length ? (
                    <li className="muted-empty">No jobs yet.</li>
                  ) : (
                    jobs.map((j) => (
                      <li
                        key={j.job_id}
                        className={`job-item ${j.job_id === currentJobId ? 'active' : ''}`}
                        onClick={() => {
                          if (j.status === 'completed') loadJobResult(j.job_id);
                          else startPolling(j.job_id);
                        }}
                      >
                        <div>
                          <div className="job-item-title">{j.song_id || 'song'}</div>
                          <div className="job-item-sub">{j.job_id} · {Math.round((j.progress || 0) * 100)}%</div>
                        </div>
                        <span className={`pill ${statusPillClass(j.status)}`}>{j.status}</span>
                      </li>
                    ))
                  )}
                </ul>
              </div>
            </aside>

            {/* WORKSPACE INSPECTOR */}
            <section className="workspace-col">
              {!currentStirDoc ? (
                <div className="card empty-hero">
                  <h2>STIR v0.1 Workspace</h2>
                  <p>Submit an audio file or pick a completed job from the history list to inspect stems, extracted melody notes, WhisperX alignment, MLCE candidate rankings, IPA sequences, and objective F0 scoreboard gates.</p>
                </div>
              ) : (
                <>
                  <div className="card">
                    <div className="result-top">
                      <div>
                        <h2>{currentStirDoc.song?.song_id} ({currentStirDoc.song?.source_language})</h2>
                        <p className="subtitle">STIR v{currentStirDoc.stir_version} · Pipeline: {currentStirDoc.provenance?.[0]?.component}</p>
                      </div>
                      <div className="action-row">
                        <span className={`pill ${statusPillClass(currentStirDoc.song?.rights?.status)}`}>
                          rights: {currentStirDoc.song?.rights?.status} {currentStirDoc.song?.rights?.licensor ? `(${currentStirDoc.song?.rights?.licensor})` : ''}
                        </span>
                        <button
                          type="button"
                          className="btn-secondary btn-sm"
                          onClick={() => {
                            const blob = new Blob([JSON.stringify(currentStirDoc, null, 2)], { type: 'application/json' });
                            const a = document.createElement('a');
                            a.href = URL.createObjectURL(blob);
                            a.download = `${currentStirDoc.song?.song_id || 'csi'}_stir.json`;
                            a.click();
                            URL.revokeObjectURL(a.href);
                          }}
                        >
                          <Download size={14} /> Download STIR JSON
                        </button>
                      </div>
                    </div>
                    {(currentStirDoc.translation_candidates || []).length === 0 && (
                      <div className="pill pill-warn" style={{ display: 'block', margin: '0 0 12px', whiteSpace: 'normal' }}>
                        No translation candidates were produced, so nothing was ranked or synthesized. Give the job source lyrics
                        or custom candidates (Pipeline &amp; Synthesis Options), or set ANTHROPIC_API_KEY on the server so it can generate them.
                      </div>
                    )}
                    <div className="stats-grid">
                      <div className="stat-card">
                        <div className="stat-label">Notes</div>
                        <div className="stat-value">{(currentStirDoc.notes || []).length}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Phrases</div>
                        <div className="stat-value">{(currentStirDoc.phrases || []).length}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Candidates</div>
                        <div className="stat-value">{(currentStirDoc.translation_candidates || []).length}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Renders</div>
                        <div className="stat-value">{(currentStirDoc.renders || []).length}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Pitch Gate</div>
                        <div className="stat-value">
                          {currentStirDoc.evaluations?.length ? `${currentStirDoc.evaluations.filter((e: any) => e.gate_decision === 'pass').length}/${currentStirDoc.evaluations.length} pass` : 'N/A'}
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* PIANO ROLL */}
                  <div className="card piano-roll-card">
                    <div className="card-header">
                      <h2>Melody Notes &amp; Word Alignment Piano Roll</h2>
                      <span className="badge">F0 &amp; WhisperX</span>
                    </div>
                    <div className="canvas-wrap">
                      <canvas ref={melodyCanvasRef} width={800} height={220} />
                    </div>
                    <div className="canvas-info">
                      <span>{canvasHoverInfo}</span>
                      <span>Time (seconds) →</span>
                    </div>
                  </div>

                  {/* AUDIO STEMS & SCOREBOARD */}
                  <div className="card">
                    <div className="card-header">
                      <h2>Audio Stems &amp; Synthesized Scoreboard</h2>
                    </div>
                    <div className="audio-scoreboard-grid">
                      {(currentStirDoc.stems || []).map((s: any) => (
                        <div key={s.stem_id} className="audio-card">
                          <div className="cand-top">
                            <strong>Stem: {s.kind} ({s.stem_id})</strong>
                            <span className="pill pill-teal">{s.sample_rate || 16000} Hz</span>
                          </div>
                          <audio controls preload="none" src={`/api/v1/jobs/${encodeURIComponent(currentJobId!)}/audio/${encodeURIComponent(s.stem_id)}`} />
                        </div>
                      ))}
                      {(currentStirDoc.renders || []).map((r: any) => {
                        const ev = (currentStirDoc.evaluations || []).find((e: any) => e.target_id === r.render_id);
                        const m = ev?.metrics || {};
                        return (
                          <div key={r.render_id} className="audio-card">
                            <div className="cand-top">
                              <strong>Render {r.render_id} ({r.synthesizer})</strong>
                              {ev?.gate_decision && <span className={`pill ${statusPillClass(ev.gate_decision)}`}>gate: {ev.gate_decision}</span>}
                            </div>
                            <audio controls preload="none" src={`/api/v1/jobs/${encodeURIComponent(currentJobId!)}/audio/${encodeURIComponent(r.render_id)}`} />
                            {ev && (
                              <div className="metrics-row">
                                {m.f0_rmse_cents !== undefined && <span className="metric-chip">F0-RMSE: {m.f0_rmse_cents}c</span>}
                                {m.f0_cents_median !== undefined && <span className="metric-chip">Median: {m.f0_cents_median}c</span>}
                                {m.rpa !== undefined && <span className="metric-chip">RPA: {(m.rpa * 100).toFixed(1)}%</span>}
                                {m.octave_error_rate !== undefined && <span className="metric-chip">OctErr: {(m.octave_error_rate * 100).toFixed(1)}%</span>}
                                {m.cer !== undefined && <span className="metric-chip" title={ev.asr_heard ? `ASR heard: ${ev.asr_heard}` : undefined}>CER: {(m.cer * 100).toFixed(1)}%</span>}
                                {m.wer !== undefined && <span className="metric-chip">WER: {(m.wer * 100).toFixed(1)}%</span>}
                                {m.cer === undefined && <span className="metric-chip" title="No ASR backend installed on the server">Intelligibility: not measured</span>}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* TRANSCRIPT & PHRASES */}
                  <div className="card">
                    <div className="card-header">
                      <h2>Transcription, Phrases &amp; MLCE Candidates</h2>
                    </div>
                    {currentStirDoc.transcript && (
                      <div className="feedback" style={{ marginBottom: '0.85rem' }}>
                        <strong>ASR Transcript ({currentStirDoc.transcript.language} · conf {Math.round((currentStirDoc.transcript.asr_confidence || 0) * 100)}%):</strong> {currentStirDoc.transcript.text}
                      </div>
                    )}
                    <div className="phrases-list">
                      {(currentStirDoc.phrases || []).map((ph: any) => {
                        const cands = (currentStirDoc.translation_candidates || []).filter((c: any) => c.phrase_id === ph.phrase_id);
                        return (
                          <div key={ph.phrase_id} className="phrase-card">
                            <div className="phrase-head">
                              <strong>{ph.phrase_id} · {ph.start_seconds}s – {ph.end_seconds}s</strong>
                              <span className="badge">{(ph.note_ids || []).length} notes</span>
                            </div>
                            {cands.map((c: any) => {
                              const sc = c.scores || {};
                              return (
                                <div key={c.candidate_id} className="cand-row">
                                  <div className="cand-top">
                                    <span className="cand-text">{c.text}</span>
                                    <span className={`pill ${statusPillClass(c.status)}`}>{c.status}</span>
                                  </div>
                                  <div className="metrics-row">
                                    {Object.entries(sc).map(([k, v]: [string, any]) => (
                                      v != null && <span key={k} className="metric-chip">{k}: {Number(v).toFixed(2)}</span>
                                    ))}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </>
              )}
            </section>
          </div>
        </section>

        {/* TAB 2: MLCE WORKBENCH */}
        <section id="tab-clips" className={`tab-panel ${activeTab === 'clips' ? 'active' : ''}`} hidden={activeTab !== 'clips'}>
          <div className="studio-grid">
            <aside className="sidebar-col">
              <div className="card">
                <div className="card-header"><h2>Add a test clip</h2><span className="badge">{clipMode === 'url' ? 'From URL' : 'Upload'}</span></div>
                <form onSubmit={addClip} className="form-stack">
                  <div className="row-2">
                    <button type="button" className={`tab-btn ${clipMode === 'url' ? 'active' : ''}`} onClick={() => setClipMode('url')}>From URL</button>
                    <button type="button" className={`tab-btn ${clipMode === 'upload' ? 'active' : ''}`} onClick={() => setClipMode('upload')}>Upload file</button>
                  </div>
                  {clipMode === 'url' ? (
                    <div className="field" key="clip-url"><label>Audio URL (http/https; the server downloads it)</label>
                      <input type="url" required value={cf.url} onChange={e => setCf({ ...cf, url: e.target.value })} placeholder="https://…/song.ogg" /></div>
                  ) : (
                    <div className="field" key="clip-file"><label>Audio file</label><input ref={clipFileRef} type="file" accept="audio/*" required /></div>
                  )}
                  <div className="field"><label>Title</label>
                    <input type="text" required value={cf.title} onChange={e => setCf({ ...cf, title: e.target.value })} /></div>
                  <div className="row-2">
                    <div className="field"><label>Sung language</label>
                      <select value={cf.language} onChange={e => setCf({ ...cf, language: e.target.value })}>
                        <option value="es">Spanish</option><option value="en">English</option></select></div>
                    <div className="field"><label>Rights</label>
                      <select value={cf.rights_status} onChange={e => setCf({ ...cf, rights_status: e.target.value })}>
                        <option value="public_domain">Public domain</option><option value="owned">I own it</option><option value="licensed">Licensed</option></select></div>
                  </div>
                  <div className="field"><label>Rights holder {cf.rights_status === 'licensed' ? '(required)' : '(optional)'}</label>
                    <input type="text" value={cf.licensor} onChange={e => setCf({ ...cf, licensor: e.target.value })} /></div>
                  <div className="field"><label>License / source reference (e.g. page URL, CC licence)</label>
                    <input type="text" value={cf.license_ref} onChange={e => setCf({ ...cf, license_ref: e.target.value })} /></div>
                  <div className="field"><label>Lyrics as sung (one phrase per line)</label>
                    <textarea rows={5} value={cf.lyrics} onChange={e => setCf({ ...cf, lyrics: e.target.value })} /></div>
                  <button type="submit" className="btn-primary" disabled={clipBusy}>{clipBusy ? 'Adding…' : 'Add to library'}</button>
                  {clipsMsg && <div className={`pill ${clipsMsg.error ? 'pill-fail' : 'pill-pass'}`} style={{ whiteSpace: 'normal' }}>{clipsMsg.msg}</div>}
                </form>
              </div>
            </aside>
            <div className="main-col">
              <div className="card">
                <div className="card-header"><h2>Clip library</h2><span className="badge">{clips.length} clip{clips.length === 1 ? '' : 's'}</span></div>
                {clips.length === 0 && <p className="muted">No clips yet. Add a real singing recording with its lyrics and rights, then run it through the pipeline. For the Phase 0 baseline, a clean solo vocal works best.</p>}
                {clips.map(c => (
                  <div key={c.id} className="card" style={{ marginBottom: 12 }}>
                    <div className="card-header">
                      <h3 style={{ margin: 0 }}>{c.title}</h3>
                      <span className="badge">{c.language.toUpperCase()} · {c.duration_s}s · {c.rights.status}</span>
                    </div>
                    <audio controls preload="none" src={`/api/v1/clips/${c.id}/audio`} style={{ width: '100%' }} />
                    {c.lyrics.length > 0 && <pre style={{ whiteSpace: 'pre-wrap', margin: '8px 0' }}>{c.lyrics.join('\n')}</pre>}
                    {c.source_url && <div className="muted" style={{ wordBreak: 'break-all' }}>Source: {c.source_url}</div>}
                    <div className="row-2" style={{ marginTop: 8 }}>
                      <button type="button" className="btn-primary" onClick={() => useClip(c)}>Run pipeline on this clip</button>
                      <button type="button" className="btn-secondary" onClick={() => removeClip(c.id)}>Delete</button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        <section id="tab-workbench" className={`tab-panel ${activeTab === 'workbench' ? 'active' : ''}`} hidden={activeTab !== 'workbench'}>
          <div className="workbench-grid">
            <div className="card">
              <div className="card-header">
                <h2>MLCE Lyric Workbench</h2>
                <button
                  type="button"
                  className="btn-ghost btn-sm"
                  onClick={() => {
                    setWbSrcLang('en');
                    setWbTgtLang('es');
                    setWbDurs('0.4, 0.4, 0.4, 0.4, 0.4');
                    setWbPitches('60, 62, 64, 65, 67');
                    setWbBudget('5');
                    setWbConcepts('');
                    setWbNegated(false);
                    setWbCandidates('Te quiero mucho\nthe love of my life\nSiempre te amaré hoy\nCanto en la noche');
                  }}
                >
                  Load Example
                </button>
              </div>
              <form onSubmit={handleWbSubmit} className="form-stack">
                <div className="row-2">
                  <div className="field">
                    <label>Source Language</label>
                    <select value={wbSrcLang} onChange={(e) => setWbSrcLang(e.target.value)}>
                      <option value="en">English (en)</option>
                      <option value="es">Spanish (es)</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>Target Language</label>
                    <select value={wbTgtLang} onChange={(e) => setWbTgtLang(e.target.value)}>
                      <option value="es">Spanish (es)</option>
                      <option value="en">English (en)</option>
                    </select>
                  </div>
                </div>

                <div className="field">
                  <label>Note Durations (comma separated)</label>
                  <input type="text" value={wbDurs} onChange={(e) => setWbDurs(e.target.value)} required />
                </div>

                <div className="field">
                  <label>MIDI Pitches (optional, comma separated)</label>
                  <input type="text" value={wbPitches} onChange={(e) => setWbPitches(e.target.value)} />
                </div>

                <div className="row-2">
                  <div className="field">
                    <label>Syllable Budget</label>
                    <input type="number" min="1" max="30" value={wbBudget} onChange={(e) => setWbBudget(e.target.value)} />
                  </div>
                  <div className="field">
                    <label>Required Concepts (comma separated)</label>
                    <input type="text" placeholder="e.g. love, night" value={wbConcepts} onChange={(e) => setWbConcepts(e.target.value)} />
                  </div>
                </div>

                <div className="field">
                  <label><input type="checkbox" checked={wbNegated} onChange={(e) => setWbNegated(e.target.checked)} /> Source Negated</label>
                </div>

                <div className="field">
                  <label>Candidate Lines (one per line)</label>
                  <textarea rows={5} value={wbCandidates} onChange={(e) => setWbCandidates(e.target.value)} required />
                </div>

                <div className="field">
                  <label><input type="checkbox" checked={wbEmitStir} onChange={(e) => setWbEmitStir(e.target.checked)} /> Emit STIR v0.1 Snippet in Response</label>
                </div>

                {wbError && <div className="feedback error">{wbError}</div>}

                <button type="submit" className="btn-primary">Rank &amp; Score Candidates</button>
              </form>
            </div>

            <div className="workspace-col">
              <div className="card">
                <div className="card-header">
                  <h2>MLCE Scoring Results</h2>
                  {wbResult && wbResult.results?.[0] && (
                    <span className={`pill ${wbResult.results[0].escalate ? 'pill-warn' : 'pill-pass'}`}>
                      {wbResult.results[0].escalate ? 'Escalated' : `Selected: ${wbResult.results[0].selected}`}
                    </span>
                  )}
                </div>
                {!wbResult ? (
                  <p className="muted-empty">Run ranking on the left panel to inspect MLCE scores, semantic similarity, phoneme fit, and constraint satisfaction.</p>
                ) : (
                  <div className="phrases-list">
                    {wbResult.results[0]?.records.map((rec: any, i: number) => (
                      <div key={i} className="phrase-card">
                        <div className="cand-top">
                          <span className="cand-text">{rec.text}</span>
                          <span className={`pill ${statusPillClass(rec.status)}`}>{rec.status}</span>
                        </div>
                        <div className="metrics-row" style={{ marginTop: '0.45rem' }}>
                          {Object.entries(rec.scores || {}).map(([k, v]: [string, any]) => (
                            v != null && <span key={k} className="metric-chip">{k}: {Number(v).toFixed(2)}</span>
                          ))}
                        </div>
                      </div>
                    ))}
                    {wbResult.stir && (
                      <div style={{ marginTop: '1rem' }}>
                        <h3 style={{ fontSize: '0.85rem', marginBottom: '0.4rem', color: 'var(--muted)' }}>STIR v0.1 Payload</h3>
                        <pre className="code-pre">{JSON.stringify(wbResult.stir, null, 2)}</pre>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>
      </main>
    </>
  );
}
