# Shared art brief — "Warhost" (working title)
Third-person fantasy army-battle game (Mount & Blade Bannerlord-like). Runs in the browser: three.js / WebGL2.
Camera is 2–60 m from things. Look: grounded, painterly-realistic PBR, like Bannerlord crossed with a premium
fantasy miniature line. Rich value contrast, visible wear, chunky readable silhouettes. Never flat single colours,
never "programmer art" primitives.

## Hard rules
* Everything is made by our own Python scripts driving Blender (`bpy` 5.3.1). No downloaded assets, textures, sounds or fonts.
* Python: `/home/user/tools/py/bin/python` (bpy, numpy, scipy, numba, scikit-image, pillow, opencv, embreex, trimesh, xatlas, fast_simplification, soundfile, imageio_ffmpeg).
* Node tools: `/home/user/tools/js/node_modules` (three, meshoptimizer, esbuild, sharp). Chromium+Playwright preinstalled (see `require('playwright')`), software GL.
* The box has 4 cores shared by several workers and no GPU. Use at most 2 threads for heavy work (`scene.render.threads_mode='FIXED'; threads=2`, `NUMBA_NUM_THREADS=2`). Prefer analytic / numpy texture generation to long Cycles bakes. Keep single commands under ~2 min.
* Units metres. In the exported GLB: Y up, origin at ground centre of the object, front faces +Z.
* Runtime files: GLB (no draco, no meshopt; plain), textures embedded as JPEG (q≈85) or WebP when alpha is needed. Allowed web formats only: JPEG, PNG, WebP, GLB, JSON, MP3, WAV.
* PBR maps: baseColor, normal (OpenGL +Y), and ORM packed (R=AO, G=roughness, B=metal) as glTF expects.
* LODs are separate top-level nodes in the same GLB named `<name>_LOD0`, `<name>_LOD1`, `<name>_LOD2`. LODs share the material.
* Source scripts go in `art/<area>/`, runtime files in `game/assets/<area>/`, preview renders (≤300 KB JPEG each) in `docs/previews/<area>/`. Write a `game/assets/<area>/manifest.json` that lists every item (file, node names, approx bounds/radius, collision hint, tris per LOD).
* Look at your own renders and iterate until they look genuinely good. Test every GLB loads through three.js GLTFLoader (node is fine, or a page in Chromium).
* Do not run git commands, do not touch files outside your own area folders. Do not read or write other repositories.
