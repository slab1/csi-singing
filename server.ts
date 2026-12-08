import express from 'express';
import cors from 'cors';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
import crypto from 'crypto';
import { Readable } from 'stream';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';

const app = express();
const port = parseInt(process.env.PORT || '3000', 10);

// --- Gateway: forward /api and /health to the real Python pipeline (csi-serve) when it is running.
// If it is not, the built-in demo handlers below answer with deterministic demo data and /health says mode:'demo'.
const BACKEND = (process.env.CSI_BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
let backendUp = false;
let lastProbeAt = 0;
let inflightProbe: Promise<boolean> | null = null;

async function probeBackend(timeoutMs = 1500): Promise<boolean> {
  if (inflightProbe) return inflightProbe;
  inflightProbe = (async () => {
    try {
      const r = await fetch(`${BACKEND}/health`, { signal: AbortSignal.timeout(timeoutMs) });
      backendUp = r.ok && (await r.json()).mode === 'live';
    } catch {
      backendUp = false;
    } finally {
      lastProbeAt = Date.now();
      inflightProbe = null;
    }
    return backendUp;
  })();
  return inflightProbe;
}
setInterval(() => probeBackend(1500), 5000).unref();

app.use(['/api', '/health'], async (req, res, next) => {
  // Fast on-demand re-probe if backend appeared between 5s ticks
  if (!backendUp && Date.now() - lastProbeAt > 400) {
    await probeBackend(250);
  }
  if (!backendUp) return next();
  try {
    const headers: Record<string, string> = {};
    for (const [k, v] of Object.entries(req.headers)) {
      if (v === undefined || ['host', 'connection', 'accept-encoding'].includes(k)) continue;
      headers[k] = Array.isArray(v) ? v.join(', ') : v;
    }
    const init: any = { method: req.method, headers };
    if (!['GET', 'HEAD'].includes(req.method)) {
      init.body = Readable.toWeb(req);
      init.duplex = 'half';
    }
    const r = await fetch(`${BACKEND}${req.originalUrl}`, init);
    res.status(r.status);
    r.headers.forEach((v, k) => {
      if (!['transfer-encoding', 'connection', 'content-encoding', 'content-length'].includes(k)) res.setHeader(k, v);
    });
    if (r.body) Readable.fromWeb(r.body as any).pipe(res);
    else res.end();
  } catch (e: any) {
    backendUp = false;
    if (!res.headersSent) res.status(502).json({ detail: `Python backend unreachable at ${BACKEND}: ${e?.message || e}` });
  }
});

app.use(cors());
app.use(express.json());

const upload = multer({ storage: multer.memoryStorage() });

interface Job {
  job_id: string;
  song_id: string;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  progress: number;
  error?: string;
  createdAt: number;
  requestData: any;
  permittedUses: string[];
  sourceLyrics?: string[];
  candidatesByPhrase?: Record<string, string[]>;
  stirDoc?: any;
}

const jobsMap = new Map<string, Job>();

const VALID_RIGHTS = new Set(['owned', 'licensed', 'public_domain', 'unverified']);
const VALID_PERMITTED_USES = new Set(['research', 'internal_demo', 'commercial_release']);

function sha256Hex(input: string | Buffer): string {
  return crypto.createHash('sha256').update(input).digest('hex');
}

// Generate WAV buffer synthesizing a sequence of MIDI notes
function generateMelodyWavBuffer(
  notes: Array<{ start_seconds: number; end_seconds: number; pitch_midi: number }> = [],
  sampleRate = 16000
): Buffer {
  const effectiveNotes = notes.length
    ? notes
    : [
        { start_seconds: 0.0, end_seconds: 0.6, pitch_midi: 60 },
        { start_seconds: 0.6, end_seconds: 1.2, pitch_midi: 64 },
        { start_seconds: 1.2, end_seconds: 1.8, pitch_midi: 67 },
        { start_seconds: 1.8, end_seconds: 2.4, pitch_midi: 65 },
      ];
  const durationSec = Math.max(1.0, ...effectiveNotes.map((n) => n.end_seconds));
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
  const blockAlign = numChannels * (bitsPerSample / 8);
  const numSamples = Math.floor(durationSec * sampleRate);
  const dataSize = numSamples * blockAlign;
  const buffer = Buffer.alloc(44 + dataSize);

  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write('WAVE', 8);
  buffer.write('fmt ', 12);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(numChannels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(byteRate, 28);
  buffer.writeUInt16LE(blockAlign, 32);
  buffer.writeUInt16LE(bitsPerSample, 34);
  buffer.write('data', 36);
  buffer.writeUInt32LE(dataSize, 40);

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    const note = effectiveNotes.find((n) => t >= n.start_seconds && t < n.end_seconds);
    let sampleVal = 0;
    if (note) {
      const freq = 440 * Math.pow(2, (note.pitch_midi - 69) / 12);
      const localT = t - note.start_seconds;
      const noteDur = Math.max(0.05, note.end_seconds - note.start_seconds);
      const env = Math.min(1, localT / 0.02) * Math.min(1, (noteDur - localT) / 0.03);
      sampleVal = Math.sin(2 * Math.PI * freq * t) * 0.42 * env;
    }
    buffer.writeInt16LE(Math.max(-32767, Math.min(32767, Math.floor(sampleVal * 32767))), 44 + i * 2);
  }

  return buffer;
}

// --- Lightweight deterministic MLCE helpers for Demo mode ---
const ES_STOP = new Set(['el', 'la', 'de', 'que', 'y', 'en', 'un', 'una', 'es', 'no', 'me', 'te', 'mi', 'tu', 'se', 'por', 'con', 'lo', 'siempre', 'hoy']);
const EN_STOP = new Set(['the', 'of', 'and', 'to', 'a', 'in', 'is', 'it', 'you', 'i', 'my', 'me', 'that', 'for', 'on', 'with']);
const NEGATIONS: Record<string, Set<string>> = {
  es: new Set(['no', 'nunca', 'jamás', 'nada', 'ni']),
  en: new Set(['not', 'never', 'no', 'nothing', "don't", "can't"]),
};

function demoTokenizeWords(text: string): string[] {
  return text.toLowerCase().match(/[a-záéíóúüñ0-9]+(?:'[a-z]+)?/g) || [];
}

function demoCountSyllables(text: string, lang: string): number {
  const words = demoTokenizeWords(text);
  let total = 0;
  for (const raw of words) {
    let w = raw.replace(/'/g, '');
    if (lang === 'en' && w.length > 2 && w.endsWith('e') && !/[aeiouy]/.test(w[w.length - 2]) && !w.endsWith('le')) {
      w = w.slice(0, -1);
    }
    const groups = w.match(lang === 'es' ? /[aeiouáéíóúüy]+/g : /[aeiouy]+/g);
    total += groups ? Math.max(1, groups.length) : 1;
  }
  return total;
}

function demoLangId(text: string, lang: string): number {
  const toks = demoTokenizeWords(text);
  if (!toks.length) return 0.0;
  const mine = lang === 'es' ? ES_STOP : EN_STOP;
  const other = lang === 'es' ? EN_STOP : ES_STOP;
  const m = toks.filter((t) => mine.has(t)).length;
  const o = toks.filter((t) => other.has(t)).length;
  if (o > m) return 0.05;
  if (m > 0) return 0.95;
  return o === 0 ? 0.92 : 0.5;
}

function demoHardFilters(text: string, item: any, budgetTol: number): string[] {
  const why: string[] = [];
  const lang = item.lang || 'es';
  const allowedRe = lang === 'es' ? /^[a-zñáéíóúü ',.¡!¿?\-\s]+$/i : /^[a-z ',.!?\-\s]+$/i;
  if (!allowedRe.test(text)) why.push('pronunciation:unmapped_characters');
  if (demoLangId(text, lang) < 0.9) why.push('language:not_target');

  const nNotes = Array.isArray(item.notes) ? item.notes.length : (item.durs || []).length;
  const budget = item.budget ?? nNotes;
  const nSyl = demoCountSyllables(text, lang);
  if (nSyl < budget - budgetTol || nSyl > budget + budgetTol) {
    why.push(`syllable_budget:${nSyl}_vs_${budget}`);
  }
  if (nSyl > nNotes || nSyl === 0) {
    why.push('timing:more_syllables_than_notes');
  }

  const toks = new Set(demoTokenizeWords(text));
  const norm = demoTokenizeWords(text).join(' ');
  const missing: string[] = [];
  for (const c of item.required_concepts || []) {
    const cl = String(c).toLowerCase().trim();
    if (!cl) continue;
    if (cl.includes(' ')) {
      if (!norm.includes(cl)) missing.push(c);
    } else if (!toks.has(cl)) {
      missing.push(c);
    }
  }
  if (missing.length) why.push(`concept:missing:${missing.join(',')}`);

  if (item.source_negated) {
    const negs = NEGATIONS[lang] || new Set();
    if (![...toks].some((t) => negs.has(t))) why.push('concept:negation_dropped');
  }
  return why;
}

function demoScoreCandidate(text: string, item: any) {
  const lang = item.lang || 'es';
  const nNotes = Math.max(1, Array.isArray(item.notes) ? item.notes.length : (item.durs || []).length);
  const budget = Math.max(1, item.budget ?? nNotes);
  const nSyl = demoCountSyllables(text, lang);
  const budgetFit = Math.max(0, 1 - Math.abs(nSyl - budget) / budget);
  const melisma = Math.max(0, nNotes - nSyl);
  const melPen = Math.max(0, melisma - 2) / nNotes;
  const singability = Math.max(0, Math.min(1, 0.5 * budgetFit + 0.3 * (1 - Math.min(1, melPen * 4)) + 0.2));

  const words = demoTokenizeWords(text);
  const longWords = words.filter((w) => w.length > 7).length;
  const phonetic = Math.max(0, Math.min(1, 1 - longWords * 0.12));

  return {
    semantic: null,
    singability: Number(singability.toFixed(4)),
    phonetic: Number(phonetic.toFixed(4)),
    prosody: null,
    naturalness: null,
  };
}

function demoRankItem(item: any, epsilon = 0.15) {
  const cands: string[] = item.candidates || [];
  const recs: any[] = cands.map((text) => {
    const why = demoHardFilters(text, item, 1);
    const rec: any = {
      text,
      status: why.length ? 'rejected_hard' : 'ranked',
      reasons: why,
      scores: {},
    };
    if (!why.length) rec.scores = demoScoreCandidate(text, item);
    return rec;
  });

  let live = recs.filter((r) => r.status === 'ranked');
  const strictEmpty = live.length === 0;
  let relaxed = false;
  if (strictEmpty && cands.length) {
    for (const r of recs) {
      const whyRel = demoHardFilters(r.text, item, 2);
      if (!whyRel.length) {
        relaxed = true;
        r.status = 'ranked';
        r.relaxed = true;
        r.scores = demoScoreCandidate(r.text, item);
      }
    }
    live = recs.filter((r) => r.status === 'ranked');
  }

  if (live.length) {
    for (const d of ['singability', 'phonetic'] as const) {
      const vals = live.map((r) => r.scores[d]).filter((v) => v != null) as number[];
      const mu = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
      const sd = vals.length ? Math.sqrt(vals.reduce((a, b) => a + Math.pow(b - mu, 2), 0) / vals.length) || 1 : 1;
      for (const r of live) {
        r._z = r._z || {};
        r._z[d] = r.scores[d] != null ? (r.scores[d] - mu) / sd : 0;
      }
    }
    for (const r of live) {
      r.total = Number(((r._z.singability || 0) + (r._z.phonetic || 0)).toFixed(4));
      delete r._z;
    }
    live.sort((a, b) => b.total - a.total);
    live[0].status = 'selected';
  }

  const escalationReasons: string[] = [];
  if (!live.length) {
    escalationReasons.push('no_candidate_passed_hard_filters');
  } else if (live.length > 1 && live[0].total - live[1].total < epsilon) {
    escalationReasons.push('top2_gap_below_epsilon');
  }
  const escalate = escalationReasons.length > 0;
  if (escalate && live.length) {
    live[0].status = 'escalated';
  }

  return {
    id: item.id || 'p001',
    escalate,
    escalation_reasons: escalationReasons,
    unfitted_standardizer: true,
    relaxed,
    strict_empty: strictEmpty,
    selected: live[0]?.text ?? null,
    records: recs,
  };
}

app.get('/health', (_req, res) => {
  res.json({ status: 'ok', mode: 'demo', celery_enabled: false, version: '0.1.0' });
});

app.get('/api/v1/jobs', (req, res) => {
  const limit = Math.max(1, Math.min(100, parseInt(String(req.query.limit || '20'), 10) || 20));
  const list = Array.from(jobsMap.values())
    .sort((a, b) => b.createdAt - a.createdAt)
    .slice(0, limit)
    .map((j) => ({
      job_id: j.job_id,
      song_id: j.song_id,
      status: j.status,
      progress: j.progress,
      error: j.error || null,
      updated_at: new Date(j.createdAt).toISOString(),
    }));
  res.json(list);
});

app.post('/api/v1/jobs', upload.single('file'), (req, res) => {
  const body = req.body;
  const rightsStatus = body.rights_status || 'unverified';
  const licensor = String(body.licensor || '');
  const requireAttestation = body.require_rights_attestation !== 'false';

  if (!VALID_RIGHTS.has(rightsStatus)) {
    return res.status(422).json({ detail: `Invalid rights_status '${rightsStatus}'` });
  }

  let permittedUses: string[] = ['research'];
  if (body.permitted_uses_json) {
    try {
      const parsed = JSON.parse(body.permitted_uses_json);
      if (!Array.isArray(parsed) || parsed.some((u) => !VALID_PERMITTED_USES.has(u))) {
        return res.status(422).json({ detail: 'permitted_uses must be a list of research, internal_demo, commercial_release' });
      }
      permittedUses = parsed;
    } catch (e: any) {
      return res.status(422).json({ detail: `Invalid permitted_uses_json: ${e?.message || e}` });
    }
  }

  if (requireAttestation) {
    if (rightsStatus === 'unverified') {
      return res.status(422).json({ detail: 'Upload requires rights attestation (owned, licensed, or public_domain).' });
    }
    if (rightsStatus === 'licensed' && !licensor.trim()) {
      return res.status(422).json({ detail: 'Licensed audio requires a non-empty licensor / rights holder.' });
    }
  }

  let sourceLyrics: string[] | undefined;
  if (body.source_lyrics_json) {
    try {
      sourceLyrics = JSON.parse(body.source_lyrics_json);
    } catch (e: any) {
      return res.status(422).json({ detail: `Invalid source_lyrics_json: ${e?.message || e}` });
    }
  }

  let candidatesByPhrase: Record<string, string[]> | undefined;
  if (body.candidates_json) {
    try {
      candidatesByPhrase = JSON.parse(body.candidates_json);
    } catch (e: any) {
      return res.status(422).json({ detail: `Invalid candidates_json: ${e?.message || e}` });
    }
  }

  const jobId = crypto.randomBytes(6).toString('hex');
  const songId = body.song_id || 'song1';

  const job: Job = {
    job_id: jobId,
    song_id: songId,
    status: 'pending',
    progress: 0.0,
    createdAt: Date.now(),
    requestData: body,
    permittedUses,
    sourceLyrics,
    candidatesByPhrase,
  };

  jobsMap.set(jobId, job);
  simulatePipeline(jobId);

  res.status(200).json({
    job_id: jobId,
    song_id: songId,
    status: 'pending',
    progress: 0.0,
    updated_at: new Date(job.createdAt).toISOString(),
  });
});

async function simulatePipeline(jobId: string) {
  const job = jobsMap.get(jobId);
  if (!job) return;

  try {
    job.status = 'processing';
    job.progress = 0.25;
    await new Promise((r) => setTimeout(r, 400));
    job.progress = 0.65;
    await new Promise((r) => setTimeout(r, 400));

    const req = job.requestData;
    const sourceLang = req.source_language || 'en';
    const targetLang = req.target_language || 'es';
    const shouldSynth = req.synthesize !== 'false';
    const provId = 'p1';
    const timestamp = new Date().toISOString();

    const defaultText =
      sourceLang === 'en'
        ? 'And when the night falls down, I hear your voice.'
        : 'Y cuando cae la noche, escucho tu voz.';

    const srcLines = job.sourceLyrics?.length ? job.sourceLyrics : [defaultText];

    const notes = [
      { note_id: 'n0001', start_seconds: 0.0, end_seconds: 0.55, pitch_midi: 60, voiced: true, confidence: 0.96, vibrato: { detected: false }, provenance_id: provId },
      { note_id: 'n0002', start_seconds: 0.55, end_seconds: 1.1, pitch_midi: 62, voiced: true, confidence: 0.95, vibrato: { detected: false }, provenance_id: provId },
      { note_id: 'n0003', start_seconds: 1.1, end_seconds: 1.65, pitch_midi: 64, voiced: true, confidence: 0.97, vibrato: { detected: false }, provenance_id: provId },
      { note_id: 'n0004', start_seconds: 1.85, end_seconds: 2.35, pitch_midi: 65, voiced: true, confidence: 0.94, vibrato: { detected: false }, provenance_id: provId },
      { note_id: 'n0005', start_seconds: 2.35, end_seconds: 2.95, pitch_midi: 67, voiced: true, confidence: 0.95, vibrato: { detected: true, rate_hz: 5.4, depth_semitones: 0.28 }, provenance_id: provId },
    ];

    const phrases = [
      { phrase_id: 'p001', note_ids: ['n0001', 'n0002', 'n0003'], start_seconds: 0.0, end_seconds: 1.65 },
      { phrase_id: 'p002', note_ids: ['n0004', 'n0005'], start_seconds: 1.85, end_seconds: 2.95 },
    ];

    const p1Cands = job.candidatesByPhrase?.p001 || job.candidatesByPhrase?.['*'] || [
      targetLang === 'es' ? 'Cae la luz' : 'Night falls down',
      targetLang === 'es' ? 'Cuando cae la noche oscura' : 'When the dark night is falling down',
    ];
    const p2Cands = job.candidatesByPhrase?.p002 || job.candidatesByPhrase?.['*'] || [
      targetLang === 'es' ? 'Tu voz' : 'Your voice',
    ];

    const r1 = demoRankItem({ id: 'p001', lang: targetLang, durs: [0.55, 0.55, 0.55], candidates: p1Cands });
    const r2 = demoRankItem({ id: 'p002', lang: targetLang, durs: [0.5, 0.6], candidates: p2Cands });

    const translationCandidates: any[] = [];
    const phoneticSequences: any[] = [];
    const evaluations: any[] = [];
    let cIdx = 1;
    let eIdx = 1;

    for (const [pid, res] of [
      ['p001', r1],
      ['p002', r2],
    ] as const) {
      for (const rec of res.records) {
        const cid = `c${String(cIdx++).padStart(4, '0')}`;
        translationCandidates.push({
          candidate_id: cid,
          phrase_id: pid,
          language: targetLang,
          text: rec.text,
          generator: 'B3',
          status: rec.status,
          rejection_reasons: rec.reasons?.length ? rec.reasons : undefined,
          scores: rec.scores,
          provenance_id: provId,
        });
        if (rec.status === 'selected' || rec.status === 'escalated') {
          const tokens = demoTokenizeWords(rec.text);
          phoneticSequences.push({
            sequence_id: `seq${String(phoneticSequences.length + 1).padStart(3, '0')}`,
            candidate_id: cid,
            language: targetLang,
            phonemes: tokens.map((w, idx) => ({ ipa: w, syllable_index: idx, stress: idx === 0 ? 'primary' : 'none' })),
            g2p_tool: 'demo-g2p',
            provenance_id: provId,
          });
        }
        if (rec.total !== undefined) {
          evaluations.push({
            evaluation_id: `e${String(eIdx++).padStart(4, '0')}`,
            target_id: cid,
            kind: 'automatic',
            metrics: { mlce_total: rec.total },
            gate_decision: rec.status === 'escalated' ? 'escalate' : rec.status === 'selected' ? 'pass' : null,
            provenance_id: provId,
          });
        }
      }
    }

    const renders = shouldSynth
      ? [
          {
            render_id: 'ren001',
            alignment_id: 'aln001',
            uri: `/api/v1/jobs/${jobId}/audio/ren001`,
            sha256: sha256Hex(`${jobId}:ren001`),
            synthesizer: req.synthesizer === 'auto' ? 'dev-sine' : req.synthesizer || 'dev-sine',
            seed: 0,
            provenance_id: provId,
          },
        ]
      : [];

    if (shouldSynth) {
      evaluations.push({
        evaluation_id: 'er001',
        target_id: 'ren001',
        kind: 'automatic',
        metrics: {
          f0_rmse_cents: 16.8,
          f0_cents_median: 1.9,
          rpa: 0.972,
          octave_error_rate: 0.008,
        },
        gate_decision: 'pass',
        provenance_id: provId,
      });
    }

    job.stirDoc = {
      stir_version: '0.1.0',
      song: {
        song_id: job.song_id,
        source_language: sourceLang,
        tempo_bpm: parseFloat(req.tempo_bpm || '110'),
        rights: {
          status: req.rights_status || 'owned',
          licensor: String(req.licensor || 'Demo Rights Holder'),
          ...(req.license_ref ? { license_ref: req.license_ref } : {}),
          ...(req.voice_consent_ref ? { voice_consent_ref: req.voice_consent_ref } : {}),
          permitted_uses: job.permittedUses,
        },
      },
      stems: [
        {
          stem_id: 'stem1',
          kind: 'lead_vocal',
          uri: `/api/v1/jobs/${jobId}/audio/stem1`,
          sha256: sha256Hex(`${jobId}:stem1`),
          sample_rate: 16000,
          provenance_id: provId,
        },
      ],
      transcript: {
        language: sourceLang,
        text: srcLines.join(' '),
        verified: false,
        asr_confidence: 0.95,
        provenance_id: provId,
      },
      segments: [
        { segment_id: 'seg1', level: 'word', text: sourceLang === 'en' ? 'And when' : 'Y cuando', start_seconds: 0.0, end_seconds: 0.55, confidence: 0.94, provenance_id: provId },
        { segment_id: 'seg2', level: 'word', text: sourceLang === 'en' ? 'the night' : 'cae la', start_seconds: 0.55, end_seconds: 1.1, confidence: 0.92, provenance_id: provId },
        { segment_id: 'seg3', level: 'word', text: sourceLang === 'en' ? 'falls down' : 'noche', start_seconds: 1.1, end_seconds: 1.65, confidence: 0.95, provenance_id: provId },
        { segment_id: 'seg4', level: 'word', text: sourceLang === 'en' ? 'I hear' : 'escucho', start_seconds: 1.85, end_seconds: 2.35, confidence: 0.93, provenance_id: provId },
        { segment_id: 'seg5', level: 'word', text: sourceLang === 'en' ? 'your voice' : 'tu voz', start_seconds: 2.35, end_seconds: 2.95, confidence: 0.95, provenance_id: provId },
      ],
      notes,
      phrases,
      translation_candidates: translationCandidates,
      phonetic_sequences: phoneticSequences,
      renders,
      evaluations,
      provenance: [
        {
          provenance_id: provId,
          component: `demo-passthrough+none+csi.f0.${req.f0_tracker || 'yin'}+csi.mlce`,
          version: '0.1.0',
          config_hash: sha256Hex(JSON.stringify({ song_id: job.song_id, sourceLang, targetLang })),
          seed: null,
          timestamp,
        },
      ],
    };

    job.status = 'completed';
    job.progress = 1.0;
  } catch (err: any) {
    job.status = 'failed';
    job.progress = 0.0;
    job.error = err?.message || String(err);
  }
}

app.get('/api/v1/jobs/:jobId', (req, res) => {
  const job = jobsMap.get(req.params.jobId);
  if (!job) return res.status(404).json({ detail: 'Job not found' });
  res.json({
    job_id: job.job_id,
    song_id: job.song_id,
    status: job.status,
    progress: job.progress,
    error: job.error || null,
    updated_at: new Date(job.createdAt).toISOString(),
  });
});

app.get('/api/v1/jobs/:jobId/result', (req, res) => {
  const job = jobsMap.get(req.params.jobId);
  if (!job) return res.status(404).json({ detail: 'Job not found' });
  if (job.status !== 'completed' || !job.stirDoc) {
    return res.status(400).json({ detail: `Job not completed (status: ${job.status})` });
  }
  res.json(job.stirDoc);
});

app.get('/api/v1/jobs/:jobId/audio/:stemId', (req, res) => {
  const job = jobsMap.get(req.params.jobId);
  if (!job || !job.stirDoc) return res.status(404).json({ detail: 'Audio artifact unavailable' });
  const exists =
    (job.stirDoc.stems || []).some((s: any) => s.stem_id === req.params.stemId) ||
    (job.stirDoc.renders || []).some((r: any) => r.render_id === req.params.stemId);
  if (!exists) return res.status(404).json({ detail: `Artifact '${req.params.stemId}' not found` });

  const wavBuf = generateMelodyWavBuffer(job.stirDoc.notes || [], 16000);
  res.setHeader('Content-Type', 'audio/wav');
  res.send(wavBuf);
});

app.post('/api/v1/mlce/rank', (req, res) => {
  const body = req.body || {};
  const items = Array.isArray(body.items) ? body.items : [];
  const epsilon = typeof body.epsilon === 'number' ? body.epsilon : 0.15;

  const results = items.map((it: any) => demoRankItem(it, epsilon));

  const response: any = { results };
  if (body.emit_stir) {
    const provId = 'p1';
    const notesOut: any[] = [];
    const phrasesOut: any[] = [];
    const candsOut: any[] = [];
    const evalsOut: any[] = [];
    let nCounter = 1;
    let cCounter = 1;
    let eCounter = 1;

    items.forEach((it: any, idx: number) => {
      const pid = it.id || `p${String(idx + 1).padStart(3, '0')}`;
      const r = results[idx];
      const phraseNoteIds: string[] = [];
      let t = 0;
      const durs: number[] = it.durs || [];
      const pitches: number[] = it.pitches || [];
      durs.forEach((d, di) => {
        const nid = `n${String(nCounter++).padStart(4, '0')}`;
        phraseNoteIds.push(nid);
        notesOut.push({
          note_id: nid,
          start_seconds: Number(t.toFixed(4)),
          end_seconds: Number((t + Number(d)).toFixed(4)),
          pitch_midi: pitches[di] ?? 60,
          voiced: true,
          confidence: 1.0,
          vibrato: { detected: false },
          provenance_id: provId,
        });
        t += Number(d);
      });
      if (phraseNoteIds.length) {
        phrasesOut.push({
          phrase_id: pid,
          note_ids: phraseNoteIds,
          start_seconds: notesOut[notesOut.length - phraseNoteIds.length].start_seconds,
          end_seconds: notesOut[notesOut.length - 1].end_seconds,
        });
      }
      for (const rec of r.records) {
        const cid = `c${String(cCounter++).padStart(4, '0')}`;
        candsOut.push({
          candidate_id: cid,
          phrase_id: pid,
          language: it.lang || 'und',
          text: rec.text,
          generator: 'B3',
          status: rec.status,
          ...(rec.reasons?.length ? { rejection_reasons: rec.reasons } : {}),
          ...(Object.keys(rec.scores || {}).length ? { scores: rec.scores } : {}),
          provenance_id: provId,
        });
        if (rec.total !== undefined) {
          evalsOut.push({
            evaluation_id: `e${String(eCounter++).padStart(4, '0')}`,
            target_id: cid,
            kind: 'automatic',
            metrics: { mlce_total: rec.total },
            gate_decision: rec.status === 'escalated' ? 'escalate' : rec.status === 'selected' ? 'pass' : null,
            provenance_id: provId,
          });
        }
      }
    });

    response.stir = {
      stir_version: '0.1.0',
      song: {
        song_id: body.song_id || 'workbench',
        source_language: body.source_language || 'en',
        rights: { status: 'unverified', licensor: '', permitted_uses: ['research'] },
      },
      stems: [],
      notes: notesOut,
      phrases: phrasesOut,
      translation_candidates: candsOut,
      evaluations: evalsOut,
      provenance: [
        {
          provenance_id: provId,
          component: 'csi.mlce.demo',
          version: '0.1.0',
          config_hash: sha256Hex(JSON.stringify({ items: items.length })),
          seed: null,
          timestamp: new Date().toISOString(),
        },
      ],
    };
  }

  res.json(response);
});

// Demo mode has no clip library: answer clearly instead of falling through to the SPA.
app.get('/api/v1/clips', (_req, res) => res.json([]));
app.all('/api/v1/clips*', (_req, res) => res.status(501).json({ detail: 'The clip library needs the Python backend. Start it with: csi-serve' }));

async function start() {
  await probeBackend();
  console.log(backendUp ? `Proxying /api to Python pipeline at ${BACKEND}` : `Python pipeline not found at ${BACKEND}: serving DEMO data (run csi-serve)`);
  const dist = path.join(path.dirname(fileURLToPath(import.meta.url)), 'dist');
  const hasDist = fs.existsSync(path.join(dist, 'index.html'));

  if (process.env.NODE_ENV === 'production' && hasDist) {
    app.use(express.static(dist));
    app.get('*', (req, res) => res.sendFile(path.join(dist, 'index.html')));
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true, allowedHosts: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }
  app.listen(port, '0.0.0.0', () => {
    console.log(`CSI Studio running on http://0.0.0.0:${port}`);
  });
}

start();
