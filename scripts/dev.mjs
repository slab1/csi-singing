// Start the real Python pipeline (csi-serve, port 8000) and the Studio gateway/UI (port 3000) together.
import { spawn } from 'node:child_process';

const py = spawn(process.env.CSI_PYTHON_CMD || 'csi-serve', ['--port', '8000'], { stdio: 'inherit' });
py.on('error', (e) => console.error(`Could not start csi-serve (${e.message}). Install with: pip install -e ".[server]"; the Studio will show DEMO data.`));
const ui = spawn('npx', ['tsx', 'server.ts'], { stdio: 'inherit', env: { ...process.env, CSI_BACKEND_URL: 'http://127.0.0.1:8000' } });
const stop = () => { py.kill(); ui.kill(); process.exit(0); };
process.on('SIGINT', stop); process.on('SIGTERM', stop);
ui.on('exit', stop);
