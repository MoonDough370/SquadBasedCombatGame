// Loading: our packed unit files, GLB scenery, textures and json, with one progress counter.
import * as THREE from 'three';
import { GLTFLoader } from './../vendor/addons/loaders/GLTFLoader.js';
const BASE = new URL('../assets/', import.meta.url).href;
const cache = new Map();
export const progress = { want: 0, got: 0, bytes: 0, cb: null, label: '' };
const once = (key, make) => { if (!cache.has(key)) { progress.want++; const p = make(); cache.set(key, p); p.then(() => { progress.got++; progress.cb?.(progress); }, e => { cache.delete(key); progress.got++; console.error('asset', key, e); }); } return cache.get(key); };
export const drop = key => cache.delete(key);
async function get(path) { const r = await fetch(BASE + path); if (!r.ok) throw new Error(r.status + ' ' + path); return r; }
export const json = path => once(path, async () => (await get(path)).json());
export const buffer = path => once('b:' + path, async () => { const b = await (await get(path)).arrayBuffer(); progress.bytes += b.byteLength; return b; });

export function parseContainer(ab) {                                         // GLB container whose extras describe raw arrays
  const dv = new DataView(ab), jl = dv.getUint32(12, true), j = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 20, jl))), o = 28 + jl;
  return { head: j.extras, view: (i, T) => { const v = j.bufferViews[i]; return new T(ab, o + v.byteOffset, v.byteLength / T.BYTES_PER_ELEMENT); } };
}
export let maxAniso = 4, texScale = 1;
export const setTexQuality = (a, s) => { maxAniso = a; texScale = s; };
export function texture(path, { srgb = false, repeat = false, flip = false, scale = texScale, mip = true } = {}) {
  return once(`t:${path}:${srgb}:${repeat}:${flip}:${scale}`, async () => {
    const blob = await (await get(path)).blob(); progress.bytes += blob.size;
    let img = await createImageBitmap(blob, { imageOrientation: flip ? 'flipY' : 'none', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    if (scale < 1) { const w = Math.max(4, img.width * scale | 0), h = Math.max(4, img.height * scale | 0), b = await createImageBitmap(img, { resizeWidth: w, resizeHeight: h, resizeQuality: 'medium' }); img.close(); img = b; }
    const t = new THREE.Texture(img); t.flipY = false; t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.anisotropy = maxAniso; t.generateMipmaps = mip; t.minFilter = mip ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
    if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping; t.needsUpdate = true; return t;
  });
}
const gl = new GLTFLoader();
// decode embedded pictures from memory: some hosts refuse the blob: request the loader would make
gl.register(P => { const seen = new Map(); P.loadImageSource = i => { if (!seen.has(i)) seen.set(i, (async () => { const s = P.json.images[i], b = await P.getDependency('bufferView', s.bufferView), t = new THREE.Texture(await createImageBitmap(new Blob([b], { type: s.mimeType }), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' })); t.needsUpdate = true; t.userData.mimeType = s.mimeType; return t; })()); return seen.get(i).then(t => t.clone()); }; return { name: 'pictures_from_memory' }; });
export const gltf = path => once('g:' + path, async () => { const b = await buffer(path); const g = await gl.parseAsync(b, BASE + path.replace(/[^/]*$/, '')); g.scene.updateMatrixWorld(true); return g; });

export const clips = name => once('c:' + name, async () => {
  const c = parseContainer(await buffer(`units/clip_${name}.glb`)), q = c.view(0, Int16Array), t = c.view(1, Int16Array), Q = new Float32Array(q.length), T = new Float32Array(t.length);
  for (let i = 0; i < q.length; i++) Q[i] = q[i] / 32767; for (let i = 0; i < t.length; i++) T[i] = t[i] / 8192;
  for (const k in c.head.clips) c.head.clips[k].name = k; return { Q, T, fps: c.head.fps, clips: c.head.clips };
});
export const unit = id => once('u:' + id, async () => {
  const [b, map, nor, orm] = await Promise.all([buffer(`units/${id}.glb`), texture(`units/${id}_c.webp`, { srgb: true }), texture(`units/${id}_n.jpg`), texture(`units/${id}_o.jpg`)]);
  const c = parseContainer(b), h = c.head, base = {
    position: new THREE.BufferAttribute(c.view(0, Int16Array), 4), normal: new THREE.BufferAttribute(c.view(1, Int8Array), 4, true), uv: new THREE.BufferAttribute(c.view(2, Uint16Array), 2, true),
    aBone: new THREE.BufferAttribute(c.view(3, Uint8Array), 4), aWeight: new THREE.BufferAttribute(c.view(4, Uint8Array), 4, true) };
  const lods = h.lods.map((n, i) => new THREE.BufferAttribute(c.view(5 + i, Uint16Array), 1));
  const rest = new Float32Array(h.rest.flat()), par = Int8Array.from(h.par), off = new Float32Array(96);
  for (let i = 0; i < 32; i++) for (let k = 0; k < 3; k++) off[i * 3 + k] = rest[i * 3 + k] - (par[i] >= 0 ? rest[par[i] * 3 + k] : 0);
  return { id, head: h, base, lods, map, nor, orm, rest, par, off, quad: !!h.meta.quad, clips: await clips(h.meta.quad ? 'q_' + id : h.rig) };
});
