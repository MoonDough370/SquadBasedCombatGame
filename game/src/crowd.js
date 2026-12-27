// Draws every soldier and mount: one draw call per (type, detail level), skinned from a single float texture.
import * as THREE from 'three';
const PARS = `
attribute vec4 aBone; attribute vec4 aWeight; attribute vec4 iA; attribute vec4 iB; uniform highp sampler2D uPal; uniform vec4 uPos;
varying vec4 vInst; varying vec4 vInstB; varying vec3 vBind;
mat4 crowdBone(float b, int row){ int x=int(b+.5)*3; vec4 a=texelFetch(uPal,ivec2(x,row),0),c=texelFetch(uPal,ivec2(x+1,row),0),d=texelFetch(uPal,ivec2(x+2,row),0); return mat4(a.x,c.x,d.x,0.,a.y,c.y,d.y,0.,a.z,c.z,d.z,0.,a.w,c.w,d.w,1.); }
mat4 crowdSkin(){ int r=int(iA.x+.5); mat4 m=crowdBone(aBone.x,r)*aWeight.x; if(aWeight.y>.001)m+=crowdBone(aBone.y,r)*aWeight.y;
#ifndef FAR_LOD
 if(aWeight.z>.001)m+=crowdBone(aBone.z,r)*aWeight.z; if(aWeight.w>.001)m+=crowdBone(aBone.w,r)*aWeight.w;
#else
 m/=max(.01,aWeight.x+aWeight.y);
#endif
 return m; }`;
const patchVertex = s => s.replace('#include <common>', '#include <common>\n' + PARS)
  .replace('#include <beginnormal_vertex>', 'mat4 cm=crowdSkin(); vec3 objectNormal=normalize(mat3(cm)*normal.xyz);\n')
  .replace('#include <begin_vertex>', `vBind=position.xyz*uPos.w+uPos.xyz; vInst=iA; vInstB=iB; vec3 transformed=(cm*vec4(vBind,1.)).xyz;\n`);
export class Crowd {
  constructor(scene, renderer, cap = 1100) {
    this.scene = scene; this.cap = cap; this.data = new Float32Array(96 * 4 * cap); this.tex = new THREE.DataTexture(this.data, 96, cap, THREE.RGBAFormat, THREE.FloatType); this.tex.minFilter = this.tex.magFilter = THREE.NearestFilter; this.tex.generateMipmaps = false; this.tex.needsUpdate = true;
    this.types = new Map(); this.free = []; this.next = 0; this.shadowMeshes = []; this.mainMeshes = []; this.lodDist = [9, 26, 62]; this.time = { value: 0 }; this.tris = 0; this.drawn = 0;
  }
  row() { return this.free.pop() ?? (this.next < this.cap ? this.next++ : -1); }
  release(r) { if (r >= 0) this.free.push(r); }
  type(as) {
    let t = this.types.get(as.id); if (t) return t; const h = as.head, uPos = { value: new THREE.Vector4(h.center[0], h.center[1], h.center[2], h.scale) }, uPal = { value: this.tex }, time = this.time;
    const mk = far => { const m = new THREE.MeshStandardMaterial({ map: as.map, normalMap: as.nor, roughnessMap: as.orm, metalnessMap: as.orm, roughness: 1, metalness: 1, normalScale: new THREE.Vector2(1, -1), side: THREE.DoubleSide, envMapIntensity: 1 });
      if (far) m.defines = { ...m.defines, FAR_LOD: 1 }; m.shadowSide = THREE.DoubleSide;
      m.onBeforeCompile = s => { s.uniforms.uPos = uPos; s.uniforms.uPal = uPal; s.uniforms.uT = time; s.vertexShader = patchVertex(s.vertexShader);
        s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec4 vInst; varying vec4 vInstB; varying vec3 vBind; uniform float uT; vec4 cNor; vec4 cOrm; float cEmi;
float ch3(vec3 p){ p=fract(p*vec3(.1031,.11369,.13787)); p+=dot(p,p.yzx+19.19); return fract((p.x+p.y)*p.z);} float cn3(vec3 p){ vec3 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(mix(ch3(i),ch3(i+vec3(1,0,0)),f.x),mix(ch3(i+vec3(0,1,0)),ch3(i+vec3(1,1,0)),f.x),f.y),mix(mix(ch3(i+vec3(0,0,1)),ch3(i+vec3(1,0,1)),f.x),mix(ch3(i+vec3(0,1,1)),ch3(i+vec3(1,1,1)),f.x),f.y),f.z);}`)
        .replace('#include <map_fragment>', `vec4 texel=texture2D(map,vMapUv); cNor=texture2D(normalMap,vNormalMapUv); cOrm=texture2D(roughnessMap,vRoughnessMapUv); diffuseColor*=texel; cEmi=smoothstep(.75,.95,cOrm.r);
 if(vInstB.w>.5){ float mk=smoothstep(.15,.5,cOrm.r)*(1.-cEmi); float l=dot(diffuseColor.rgb,vec3(.3,.55,.15)); vec3 t=vInstB.rgb*(l/ max(.02,dot(vInstB.rgb,vec3(.3,.55,.15)))); diffuseColor.rgb=mix(diffuseColor.rgb,mix(t,vInstB.rgb,.25),mk); }
 float gore=vInst.y; if(gore>.01){ float n=cn3(vBind*9.)*.6+cn3(vBind*27.)*.4; float g=smoothstep(1.-gore*.75,1.08-gore*.6,n); diffuseColor.rgb=mix(diffuseColor.rgb,vInst.w>.5?vec3(.05,.07,.035):vec3(.16,.008,.006),g*.9); cOrm.g=mix(cOrm.g,.28,g); cOrm.b*=1.-g; }
 float mud=(1.-smoothstep(.0,.55,vBind.y))*.45; diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.11,.085,.06),mud*cn3(vBind*14.)); cOrm.g=mix(cOrm.g,.95,mud);`)
        .replace('#include <roughnessmap_fragment>', 'float roughnessFactor=clamp(cOrm.g,.12,1.);').replace('#include <metalnessmap_fragment>', 'float metalnessFactor=cOrm.b;')
        .replace('#include <normal_fragment_maps>', 'vec3 mapN; mapN.xy=(cNor.xy*2.-1.)*normalScale; mapN.z=sqrt(max(.05,1.-dot(mapN.xy,mapN.xy))); normal=normalize(tbn*mapN);')
        .replace('#include <aomap_fragment>', `float ao=mix(1.,cNor.b,.9); reflectedLight.indirectDiffuse*=ao; reflectedLight.indirectSpecular*=ao*ao; reflectedLight.directDiffuse*=mix(1.,ao,.45); reflectedLight.directSpecular*=mix(1.,ao,.6);
 float rim=pow(1.-saturate(dot(normal,normalize(vViewPosition))),3.5); reflectedLight.indirectDiffuse+=irradiance*diffuseColor.rgb*rim*.35*ao;`)
        .replace('#include <emissivemap_fragment>', 'totalEmissiveRadiance+=texel.rgb*cEmi*(4.5+1.2*sin(uT*5.+vInst.x)); totalEmissiveRadiance+=vInst.z*vec3(1.,.55,.25)*.5;'); };
      m.customProgramCacheKey = () => 'crowd' + (far ? 1 : 0); return m; };
    const near = mk(false), farm = mk(true), depth = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide }); depth.defines = { FAR_LOD: 1 }; depth.onBeforeCompile = s => { s.uniforms.uPos = uPos; s.uniforms.uPal = uPal; s.vertexShader = patchVertex(s.vertexShader).replace('#include <begin_vertex>', '').replace('vec3 transformed=(cm*', 'mat4 cm=crowdSkin(); vec3 transformed=(cm*'); }; depth.customProgramCacheKey = () => 'crowdDepth';
    t = { as, lists: [], shadow: null, near, farm };
    const mesh = (lod, mat, shadow) => { const g = new THREE.InstancedBufferGeometry(); for (const k in as.base) g.setAttribute(k, as.base[k]); g.setIndex(as.lods[lod]); const L = { n: 0, cap: 0, g, a: null, b: null }; this.grow(L, 16); g.instanceCount = 0; const m = new THREE.Mesh(g, mat); m.frustumCulled = false; m.matrixAutoUpdate = false; m.castShadow = !!shadow; m.receiveShadow = !shadow; if (shadow) { m.customDepthMaterial = depth; m.visible = false; this.shadowMeshes.push(m); } else this.mainMeshes.push(m); m.userData.list = L; this.scene.add(m); L.mesh = m; L.tris = as.lods[lod].count / 3; return L; };
    for (let i = 0; i < 4; i++) t.lists.push(mesh(i, i < 2 ? near : farm)); t.shadow = mesh(Math.min(2, as.lods.length - 1), farm, true); this.types.set(as.id, t); return t;
  }
  grow(L, n) { L.cap = n; const a = new Float32Array(n * 4), b = new Float32Array(n * 4); if (L.a) { a.set(L.a.array); b.set(L.b.array); } L.a = new THREE.InstancedBufferAttribute(a, 4); L.b = new THREE.InstancedBufferAttribute(b, 4); L.a.setUsage(THREE.DynamicDrawUsage); L.b.setUsage(THREE.DynamicDrawUsage); L.g.setAttribute('iA', L.a); L.g.setAttribute('iB', L.b); L.g.dispose?.(); }
  begin() { for (const t of this.types.values()) { for (const l of t.lists) l.n = 0; t.shadow.n = 0; } this.tris = this.drawn = 0; }
  put(L, row, gore, flash, kind, tint) { if (L.n >= L.cap) this.grow(L, L.cap * 2); const o = L.n++ * 4, a = L.a.array, b = L.b.array; a[o] = row; a[o + 1] = gore; a[o + 2] = flash; a[o + 3] = kind; if (tint) { b[o] = tint[0]; b[o + 1] = tint[1]; b[o + 2] = tint[2]; b[o + 3] = 1; } else b[o + 3] = 0; }
  add(as, row, dist, visible, shadow, gore, flash, kind, tint) {
    const t = this.type(as), k = as.head.meta.monster ? .6 : 1, d = dist * k, D = this.lodDist;
    if (visible) { const l = d < D[0] ? 0 : d < D[1] ? 1 : d < D[2] ? 2 : 3; this.put(t.lists[l], row, gore, flash, kind, tint); this.tris += t.lists[l].tris; this.drawn++; }
    if (shadow) this.put(t.shadow, row, 0, 0, 0, null);
  }
  end() { for (const t of this.types.values()) for (const L of [...t.lists, t.shadow]) { L.g.instanceCount = L.n; if (L !== t.shadow) L.mesh.visible = L.n > 0; if (L.n) { L.a.clearUpdateRanges(); L.a.addUpdateRange(0, L.n * 4); L.a.needsUpdate = true; L.b.clearUpdateRanges(); L.b.addUpdateRange(0, L.n * 4); L.b.needsUpdate = true; } } this.tex.needsUpdate = true; }
  dispose() { for (const t of this.types.values()) { for (const L of [...t.lists, t.shadow]) { this.scene.remove(L.mesh); L.g.dispose(); } t.near.dispose(); t.farm.dispose(); } this.tex.dispose(); this.types.clear(); this.shadowMeshes.length = this.mainMeshes.length = 0; }
}
export function hookShadows(renderer, list) {                               // cheap proxies are visible only while shadow maps render
  const sm = renderer.shadowMap, orig = sm.render; sm.render = (l, s, c) => { const L = list(); for (const m of L) m.visible = m.userData.list.g.instanceCount > 0; orig.call(sm, l, s, c); for (const m of L) m.visible = false; };
}
