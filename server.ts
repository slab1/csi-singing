import express from 'express';
import cors from 'cors';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
import { Readable } from 'stream';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';

const app = express();
const port = parseInt(process.env.PORT || '3000', 10);

// --- Gateway: forward /api and /health to the real Python pipeline (csi-serve) when it is running.
// If it is not, the built-in demo handlers below answer with CANNED data and /health says mode:'demo'.
const BACKEND = (process.env.CSI_BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
let backendUp = false;
async function probeBackend() {
  try {
    const r = await fetch(`${BACKEND}/health`, { signal: AbortSignal.timeout(1500) });
    backendUp = r.ok && (await r.json()).mode === 'live';
  } catch {
    backendUp = false;
  }
}
setInterval(probeBackend, 5000).unref();

app.use(['/api', '/health'], async (req, res, next) => {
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
  stirDoc?: any;
}

const jobsMap = new Map<string, Job>();

// Helper to generate WAV buffer (sine wave tone)
function generateWavBuffer(durationSec = 2, freq = 440, sampleRate = 16000): Buffer {
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
  const blockAlign = numChannels * (bitsPerSample / 8);
  const dataSize = Math.floor(durationSec * sampleRate) * blockAlign;
  const chunkSize = 36 + dataSize;
  const buffer = Buffer.alloc(44 + dataSize);

  // RIFF header
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(chunkSize, 4);
  buffer.write('WAVE', 8);

  // fmt chunk
  buffer.write('fmt ', 12);
  buffer.writeUInt32LE(16, 16); // SubChunk1Size (16 for PCM)
  buffer.writeUInt16LE(1, 20);  // AudioFormat (1 for PCM)
  buffer.writeUInt16LE(numChannels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(byteRate, 28);
  buffer.writeUInt16LE(blockAlign, 32);
  buffer.writeUInt16LE(bitsPerSample, 34);

  // data chunk
  buffer.write('data', 36);
  buffer.writeUInt32LE(dataSize, 40);

  const numSamples = Math.floor(durationSec * sampleRate);
  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    const sample = Math.sin(2 * Math.PI * freq * t) * 0.5 * 32767;
    buffer.writeInt16LE(Math.floor(sample), 44 + i * 2);
  }

  return buffer;
}

app.get('/health', (req, res) => {
  res.json({ status: 'ok', mode: 'demo', celery_enabled: false, version: '0.1.0' });
});

app.get('/api/v1/jobs', (req, res) => {
  const limit = parseInt(String(req.query.limit || '20'), 10);
  const list = Array.from(jobsMap.values())
    .sort((a, b) => b.createdAt - a.createdAt)
    .slice(0, limit)
    .map(j => ({
      job_id: j.job_id,
      song_id: j.song_id,
      status: j.status,
      progress: j.progress,
      error: j.error,
      created_at: new Date(j.createdAt).toISOString()
    }));
  res.json(list);
});

app.post('/api/v1/jobs', upload.single('file'), (req, res) => {
  const body = req.body;
  const rightsStatus = body.rights_status || 'owned';
  const licensor = body.licensor || '';

  // Copyright Guard
  if (rightsStatus === 'unverified') {
    return res.status(422).json({ detail: 'Unverified uploads are blocked by copyright guard. Select owned, licensed, or public_domain.' });
  }
  if (rightsStatus === 'licensed' && !licensor.trim()) {
    return res.status(422).json({ detail: 'Licensed audio requires a non-empty licensor / rights holder.' });
  }

  const jobId = `job_${Math.random().toString(36).substring(2, 9)}`;
  const songId = body.song_id || 'song1';

  const job: Job = {
    job_id: jobId,
    song_id: songId,
    status: 'pending',
    progress: 0.0,
    createdAt: Date.now(),
    requestData: body
  };

  jobsMap.set(jobId, job);

  // Simulate pipeline execution asynchronously
  simulatePipeline(jobId);

  res.status(202).json({
    job_id: jobId,
    status: 'pending',
    progress: 0.0,
    message: 'Job queued successfully'
  });
});

async function simulatePipeline(jobId: string) {
  const job = jobsMap.get(jobId);
  if (!job) return;

  job.status = 'processing';
  job.progress = 0.15;

  await new Promise(r => setTimeout(r, 600));
  job.progress = 0.45;

  await new Promise(r => setTimeout(r, 600));
  job.progress = 0.80;

  await new Promise(r => setTimeout(r, 600));

  // Build STIR v0.1 Document
  const req = job.requestData;
  const sourceLang = req.source_language || 'en';
  const targetLang = req.target_language || 'es';

  job.stirDoc = {
    stir_version: '0.1.0',
    song: {
      song_id: job.song_id,
      source_language: sourceLang,
      target_language: targetLang,
      tempo_bpm: parseFloat(req.tempo_bpm || '110'),
      rights: {
        status: req.rights_status || 'owned',
        licensor: req.licensor || 'Studio Artist',
        license_ref: req.license_ref || 'REF-001',
        voice_consent_ref: req.voice_consent_ref || 'CONSENT-001',
        permitted_uses: req.permitted_uses_json ? JSON.parse(req.permitted_uses_json) : ['research']
      }
    },
    provenance: [
      {
        component: 'csi-pipeline-v1',
        f0_tracker: req.f0_tracker || 'rmvpe',
        revise_rounds: parseInt(req.revise_rounds || '2', 10),
        synthesizer: req.synthesizer || 'soulx',
        timestamp: new Date().toISOString()
      }
    ],
    transcript: {
      language: sourceLang,
      asr_confidence: 0.96,
      text: sourceLang === 'en' ? "And when the night is falling down, I hear your voice calling." : "Y cuando cae la noche, escucho tu voz llamando."
    },
    segments: [
      { segment_id: "seg1", start_seconds: 0.0, end_seconds: 1.8, text: sourceLang === 'en' ? "And when the night" : "Y cuando cae" },
      { segment_id: "seg2", start_seconds: 1.8, end_seconds: 3.5, text: sourceLang === 'en' ? "is falling down" : "la noche" },
      { segment_id: "seg3", start_seconds: 3.5, end_seconds: 5.2, text: sourceLang === 'en' ? "I hear your voice" : "escucho tu voz" }
    ],
    notes: [
      { note_id: "n1", pitch_midi: 60, start_seconds: 0.0, end_seconds: 0.6, syllable: "And" },
      { note_id: "n2", pitch_midi: 62, start_seconds: 0.6, end_seconds: 1.2, syllable: "when" },
      { note_id: "n3", pitch_midi: 64, start_seconds: 1.2, end_seconds: 1.8, syllable: "night" },
      { note_id: "n4", pitch_midi: 65, start_seconds: 1.8, end_seconds: 2.6, syllable: "fall" },
      { note_id: "n5", pitch_midi: 67, start_seconds: 2.6, end_seconds: 3.5, syllable: "down" }
    ],
    phrases: [
      { phrase_id: "ph1", start_seconds: 0.0, end_seconds: 1.8, note_ids: ["n1", "n2", "n3"] },
      { phrase_id: "ph2", start_seconds: 1.8, end_seconds: 3.5, note_ids: ["n4", "n5"] }
    ],
    translation_candidates: [
      {
        candidate_id: "c1",
        phrase_id: "ph1",
        text: targetLang === 'es' ? "Y cuando cae la noche" : "And when the night falls",
        status: "selected",
        scores: { semantic_sim: 0.94, phoneme_fit: 0.89, rhythm_match: 0.92, composite: 0.92 },
        rejection_reasons: []
      },
      {
        candidate_id: "c2",
        phrase_id: "ph1",
        text: targetLang === 'es' ? "Mientras la noche cae" : "While the night descends",
        status: "candidate",
        scores: { semantic_sim: 0.88, phoneme_fit: 0.82, rhythm_match: 0.85, composite: 0.85 },
        rejection_reasons: []
      },
      {
        candidate_id: "c3",
        phrase_id: "ph2",
        text: targetLang === 'es' ? "Yo escucho tu voz" : "I hear your voice calling",
        status: "selected",
        scores: { semantic_sim: 0.95, phoneme_fit: 0.91, rhythm_match: 0.94, composite: 0.93 },
        rejection_reasons: []
      }
    ],
    phonetic_sequences: [
      { candidate_id: "c1", phonemes: [{ ipa: "i" }, { ipa: "kwan" }, { ipa: "do" }, { ipa: "ka" }, { ipa: "e" }] },
      { candidate_id: "c3", phonemes: [{ ipa: "ʝo" }, { ipa: "es" }, { ipa: "ku" }, { ipa: "tʃo" }] }
    ],
    stems: [
      { stem_id: "vocal", kind: "isolated_vocal", sample_rate: 16000, uri: `jobs/${jobId}/audio/vocal` },
      { stem_id: "accomp", kind: "accompaniment", sample_rate: 16000, uri: `jobs/${jobId}/audio/accomp` }
    ],
    renders: [
      { render_id: "ren1", synthesizer: req.synthesizer || "soulx", uri: `jobs/${jobId}/audio/ren1` }
    ],
    evaluations: [
      {
        target_id: "ren1",
        gate_decision: "pass",
        metrics: {
          f0_rmse_cents: 18.4,
          f0_cents_median: 2.1,
          rpa: 0.965,
          octave_error_rate: 0.012
        }
      }
    ]
  };

  job.status = 'completed';
  job.progress = 1.0;
}

app.get('/api/v1/jobs/:jobId', (req, res) => {
  const job = jobsMap.get(req.params.jobId);
  if (!job) return res.status(404).json({ detail: 'Job not found' });
  res.json({
    job_id: job.job_id,
    song_id: job.song_id,
    status: job.status,
    progress: job.progress,
    error: job.error
  });
});

app.get('/api/v1/jobs/:jobId/result', (req, res) => {
  const job = jobsMap.get(req.params.jobId);
  if (!job) return res.status(404).json({ detail: 'Job not found' });
  if (job.status !== 'completed' || !job.stirDoc) {
    return res.status(400).json({ detail: 'Job not yet completed' });
  }
  res.json(job.stirDoc);
});

app.get('/api/v1/jobs/:jobId/audio/:stemId', (req, res) => {
  const job = jobsMap.get(req.params.jobId);
  if (!job) return res.status(404).json({ detail: 'Job not found' });
  const wavBuf = generateWavBuffer(2.5, 440, 16000);
  res.setHeader('Content-Type', 'audio/wav');
  res.send(wavBuf);
});

app.post('/api/v1/mlce/rank', (req, res) => {
  const body = req.body;
  const items = body.items || [];
  const results = items.map((item: any) => {
    const cands = item.candidates || [];
    const scored = cands.map((text: string, idx: number) => {
      const isSelected = idx === 0;
      return {
        text,
        status: isSelected ? 'selected' : 'candidate',
        scores: {
          semantic_sim: 0.90 + Math.random() * 0.08,
          phoneme_fit: 0.85 + Math.random() * 0.1,
          rhythm_match: 0.88 + Math.random() * 0.1,
          composite: 0.88 + Math.random() * 0.1
        },
        rejections: []
      };
    });
    return {
      phrase_id: item.id || 'p001',
      selected: scored[0]?.text || null,
      escalate: false,
      escalation_reasons: [],
      records: scored
    };
  });

  const response: any = { results };
  if (body.emit_stir) {
    response.stir = {
      stir_version: '0.1.0',
      mlce_workbench: {
        song_id: body.song_id || 'workbench',
        source_language: body.source_language || 'en',
        items_ranked: items.length,
        timestamp: new Date().toISOString()
      }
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
    // dev (or fallback if dist not built): serve the React app through Vite middleware on the same port as the API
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
