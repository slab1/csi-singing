#!/usr/bin/env bash
# Integration smoke test: Python pipeline (csi-serve) behind the Node gateway, through the real HTTP path.
set -euo pipefail
WORK=$(mktemp -d); cd "$WORK"
python - <<'PY'
import numpy as np
from csi.audio import write_wav
sr = 16000; t = np.arange(int(2.4 * sr)) / sr
x = np.zeros_like(t)
for s, e, f in [(0, .6, 261.6), (.6, 1.2, 329.6), (1.2, 1.8, 392.0), (1.8, 2.4, 349.2)]:
    m = (t >= s) & (t < e); x[m] = 0.4 * np.sin(2 * np.pi * f * t[m])
write_wav("tone.wav", x, sr)
PY
csi-serve --port 8000 > py.log 2>&1 & PY=$!
(cd "$OLDPWD" && npx tsx server.ts > "$WORK/node.log" 2>&1) & NODE=$!
trap 'kill $PY $NODE 2>/dev/null || true' EXIT
for i in $(seq 1 60); do curl -sf localhost:3000/health >/dev/null && break; sleep 1; done
sleep 6   # gateway probes the backend every 5 s
H=$(curl -sf localhost:3000/health); echo "$H"
echo "$H" | grep -q '"mode":"live"' || { echo "gateway is not proxying to the Python backend"; cat node.log py.log; exit 1; }
curl -sf localhost:3000/ | grep -qi "<div id=\"root\"" || { echo "UI not served"; exit 1; }
JOB=$(curl -sf -F file=@tone.wav -F song_id=smoke -F rights_status=owned -F licensor=CI \
  -F 'candidates_json={"*": ["Mi corazón", "Te amo"]}' -F synthesize=true -F synthesizer=dev localhost:3000/api/v1/jobs)
ID=$(echo "$JOB" | python -c "import sys,json;print(json.load(sys.stdin)['job_id'])")
for i in $(seq 1 60); do
  S=$(curl -sf localhost:3000/api/v1/jobs/$ID | python -c "import sys,json;print(json.load(sys.stdin)['status'])")
  [ "$S" = completed ] && break; [ "$S" = failed ] && { echo "job failed"; cat py.log; exit 1; }; sleep 1
done
[ "$S" = completed ] || { echo "job timed out"; exit 1; }
curl -sf localhost:3000/api/v1/jobs/$ID/result | python -c "
import sys, json
d = json.load(sys.stdin)
assert d['stir_version'] == '0.1.0' and len(d['notes']) >= 3, d['notes']
assert d['renders'], 'no renders'
assert any(e['target_id'].startswith('ren') and 'f0_cents_median' in e['metrics'] for e in d['evaluations'])
print('OK:', len(d['notes']), 'notes,', len(d['renders']), 'render(s)')"
