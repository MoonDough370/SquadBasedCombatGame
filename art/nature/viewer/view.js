import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { patchFoliage } from './foliage.js';
window.run = async (o) => {
  const W = o.w, H = o.h, r = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true }); r.setSize(W, H); document.body.appendChild(r.domElement);
  r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = o.exposure ?? 0.62; r.shadowMap.enabled = !o.noshadow; r.shadowMap.type = THREE.PCFShadowMap;
  const s = new THREE.Scene(), T = new THREE.TextureLoader(), L = new GLTFLoader(), A = '/game/assets/nature/', sky = (await (await fetch(A + 'sky/sky.json')).json()).skies[o.sky || 'noon'];
  const bg = await T.loadAsync(A + (sky.file)); bg.mapping = THREE.EquirectangularReflectionMapping; bg.colorSpace = THREE.SRGBColorSpace; s.background = bg; s.backgroundIntensity = 1.5;
  const c3 = a => new THREE.Color(a[0], a[1], a[2]); s.fog = new THREE.Fog(c3(sky.fogColor), o.fog?.[0] ?? 150, o.fog?.[1] ?? 2500);
  const S = o.span || 40, sun = new THREE.DirectionalLight(c3(sky.sunColor), sky.sunIntensity * 1.2); const d = new THREE.Vector3(...(o.sun || sky.sunDirection)); const tg = new THREE.Vector3(...(o.target || [0, 3, 0])); sun.position.copy(d).multiplyScalar(300).add(tg); sun.target.position.copy(tg); s.add(sun, sun.target); sun.castShadow = true; sun.shadow.mapSize.set(4096, 4096); Object.assign(sun.shadow.camera, { left: -S, right: S, top: S, bottom: -S, near: 1, far: 700 }); sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.05;
  s.add(new THREE.HemisphereLight(c3(sky.hemiSky), c3(sky.hemiGround), sky.hemiIntensity * 2.6));
  if (o.ground) { const m = new THREE.MeshStandardMaterial({ roughness: 1 }); for (const [k, x] of [['map', '_c'], ['normalMap', '_n']]) { const t = await T.loadAsync(A + 'ground/' + o.ground + x + '.jpg'); t.wrapS = t.wrapT = 1000; t.repeat.set(o.gsize ? o.gsize / 4 : 250, o.gsize ? o.gsize / 4 : 250); t.anisotropy = 8; if (k == 'map') t.colorSpace = THREE.SRGBColorSpace; m[k] = t; } const g = new THREE.Mesh(new THREE.PlaneGeometry(o.gsize || 1000, o.gsize || 1000), m); g.rotation.x = -Math.PI / 2; g.receiveShadow = true; s.add(g); }
  const cache = {}, info = {};
  const get = async f => cache[f] ??= await L.loadAsync(A + f).then(g => { g.scene.traverse(m => { if (m.isMesh) { const l = m.material.alphaTest > 0; if (m.material.map) m.material.map.anisotropy = 4; if (m.geometry.attributes.color && !m.material._p) { m.material._p = 1; if (!o.nopatch && m.material.name != "rock") patchFoliage(m.material, { leaf: l, wind: 0 }); } m.castShadow = true; m.receiveShadow = !/LOD2/.test(m.name); info[f + ':' + m.name] = [m.geometry.index.count / 3, m.geometry.attributes.position.count]; } }); return g.scene; });
  for (const i of o.items || []) { const g = await get(i.file), n = g.getObjectByName(i.node); if (!n) throw new Error('missing ' + i.node); 
    if (i.inst) { n.traverse(m => { if (!m.isMesh) return; const im = new THREE.InstancedMesh(m.geometry, m.material, i.inst.length); const M = new THREE.Matrix4(); i.inst.forEach((q, k) => { M.compose(new THREE.Vector3(q[0], q[1], q[2]), new THREE.Quaternion().setFromEuler(new THREE.Euler(0, q[3], 0)), new THREE.Vector3(q[4], q[4], q[4])); im.setMatrixAt(k, M); }); im.receiveShadow = true; im.castShadow = !!i.cast; im.frustumCulled = false; s.add(im); }); continue; }
    const c = n.clone(); c.position.set(...i.pos); c.rotation.y = i.rot || 0; c.scale.multiplyScalar(i.scale || 1); s.add(c); }
  const cam = o.ortho ? new THREE.OrthographicCamera(-o.ortho, o.ortho, o.ortho * H / W, -o.ortho * H / W, .1, 5000) : new THREE.PerspectiveCamera(o.fov || 40, W / H, .1, 5000); cam.position.set(...o.eye); cam.lookAt(...(o.target || [0, 3, 0]));
  r.render(s, cam); return info;
};
