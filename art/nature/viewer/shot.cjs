// node shot.cjs scene.json out.jpg  - renders a scene description through three.js in headless Chromium
const http = require('http'), fs = require('fs'), path = require('path'), root = path.resolve(__dirname, '../../..'); const N = '/home/user/tools/js/node_modules/';
const { chromium } = require('/opt/node22/lib/node_modules/playwright');
(async () => {
  const js = require(N + 'esbuild').buildSync({ entryPoints: [__dirname + '/view.js'], bundle: true, write: false, nodePaths: [N], format: 'iife' }).outputFiles[0].text;
  const mime = { '.jpg': 'image/jpeg', '.json': 'application/json', '.glb': 'model/gltf-binary', '.webp': 'image/webp' };
  const srv = http.createServer((q, r) => { const u = decodeURIComponent(q.url.split('?')[0]); if (u == '/') { r.setHeader('content-type', 'text/html'); return r.end('<style>body{margin:0}</style><body></body>'); } const f = path.join(root, u); if (!f.startsWith(root) || !fs.existsSync(f)) { r.statusCode = 404; return r.end(); } r.setHeader('content-type', mime[path.extname(f)] || 'application/octet-stream'); fs.createReadStream(f).pipe(r); }).listen(0);
  const sc = JSON.parse(fs.readFileSync(process.argv[2])), shots = Array.isArray(sc) ? sc : [sc]; const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  for (let i = 0; i < shots.length; i++) { const o = shots[i]; const p = await b.newPage({ viewport: { width: o.w, height: o.h } }); p.on('console', m => { if (m.type() == 'error' || /WebGL|THREE/.test(m.text())) console.log(m.text().slice(0, 900)); }); p.on('pageerror', e => console.log('ERR', e.message)); await p.goto('http://localhost:' + srv.address().port + '/'); await p.addScriptTag({ content: js });
    const info = await p.evaluate(o => window.run(o), o); if (o.info) console.log(JSON.stringify(info)); const out = o.out || process.argv[3]; let q = o.q || 88, buf; do { buf = await p.screenshot({ type: 'jpeg', quality: q }); q -= 6; } while (buf.length > 300e3 && o.cap && q > 30); fs.writeFileSync(out, buf); await p.close(); }
  await b.close(); srv.close();
})().catch(e => { console.error(e); process.exit(1); });
