// Reference shader patch for every foliage material in art/nature (cover, tree leaves, impostors, bushes).
// COLOR_0 is data, not tint: R = wind weight, G = ambient occlusion, B = per-card phase.
// 1. three.js would multiply albedo by COLOR_0 -> vertexColors=false, attribute is declared by hand
// 2. double-sided materials flip normals on back faces -> undone, the authored volume normals are for both sides
// 3. cards seen edge-on fade out instead of showing as lines / crosses
// 4. alpha is boosted with the mip level so distant crowns do not thin out
export function patchFoliage(mat, { wind = 0.25, time = { value: 0 }, leaf = true } = {}) {
  mat.vertexColors = false;
  mat.onBeforeCompile = (s) => {
    s.uniforms.uTime = time;
    s.uniforms.uWind = { value: wind };
    s.vertexShader = s.vertexShader
      .replace('#include <common>', `#include <common>
attribute vec4 color; varying float vAO; uniform float uTime; uniform float uWind;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
vAO = color.g;
{ vec4 wp = vec4(position, 1.0);
#ifdef USE_INSTANCING
  wp = instanceMatrix * wp;
#endif
  wp = modelMatrix * wp; float w = color.r * color.r * uWind;
  float a = sin(uTime * 1.3 + wp.x * .08 + wp.z * .11), b = sin(uTime * 3.7 + color.b * 6.283 + wp.x * .7);
  transformed.xz += w * vec2(a + b * .35, a * .6 - b * .3); }`);
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float vAO;')
      .replace('#include <map_fragment>', `#include <map_fragment>
diffuseColor.rgb *= vAO;
${leaf ? `{ vec2 t = vMapUv * vec2(textureSize(map, 0)); float m = max(0., .5 * log2(max(dot(dFdx(t), dFdx(t)), dot(dFdy(t), dFdy(t))))); diffuseColor.a *= 1. + m * .13;
  vec3 fn = normalize(cross(dFdx(vViewPosition), dFdy(vViewPosition))); diffuseColor.a *= smoothstep(.04, .34, abs(dot(fn, normalize(vViewPosition)))); }` : ''}`);
    if (leaf) s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', THREE_NFB)
      .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\nreflectedLight.indirectDiffuse *= 1.45;'); // cheap leaf translucency
  };
  mat.customProgramCacheKey = () => 'foliage' + leaf;
  return mat;
}
const THREE_NFB = 'float faceDirection = 1.0; vec3 normal = normalize( vNormal ); vec3 nonPerturbedNormal = normal;';
