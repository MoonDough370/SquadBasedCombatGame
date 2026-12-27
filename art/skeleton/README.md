# Skeleton hero

An undead skeleton swordsman for The Hollow, sculpted, textured, rigged and animated entirely by the Python in this folder. No downloaded assets.

| File | What it is |
|---|---|
| `../blend/skeleton_hero.blend` | Rig, three levels of detail, every clip as an action, 4K textures packed |
| `export/skeleton_hero.glb` | Game file: full mesh, 2K textures, all 30 clips |
| `export/skeleton_hero_lod1.glb`, `_lod2.glb` | Lighter meshes on the same skeleton, 1K textures, no clips (play the clips from the main file) |
| `export/skeleton_hero.json` | Clip lengths, loop flags, hit windows, ground speeds, sockets, triangle counts |
| `../../docs/renders/skeleton/` | Turnaround, close-ups and the animation reel |

About 72,000 / 26,000 / 9,000 triangles. 74 bones, at most 4 weights per vertex. 1.8 m tall, metres, faces -Y in Blender and +Z in the GLB. The sword is its own mesh on `wpn_r`; `wpn_l` is a spare socket.

## Clips (30 fps)

- **Idle**: `idle`, `idle_combat` (loops), `idle_twitch`, `roar`
- **Movement** (loops, in place): `walk`, `run`, `walk_back`, `strafe_left`, `strafe_right`; plus `jump`
- **Attack**: `attack_slash_right`, `attack_slash_left`, `attack_overhead`, `attack_thrust`, `attack_combo`, `attack_spin`, `attack_claw`
- **Defence**: `block` (hold the last pose), `block_hit`
- **Hit**: `hit_front`, `hit_left`, `hit_right`, `hit_back`, `stagger`, `knockdown`, `get_up`
- **Death**: `death_backward`, `death_forward`, `death_shatter` (falls to pieces, rigid-body simulated), `rise_shatter` (pulls itself back together)

Move the character at the `ground_speed` in the manifest, or scale playback by speed / `ground_speed`, and the feet do not slide. `hit_window` is the time in seconds when the blade is live; the same moments are pose markers on the actions. Cloth and rattling are baked into the bones, so no physics is needed at run time.

## Rebuild

Needs Python with `bpy numpy numba scikit-image xatlas embreex trimesh fast_simplification opencv-python pillow`.

```
export SK_WORK=/tmp/sk
./run.sh sculpt && ./run.sh atlas && ./run.sh bake    # shapes, UVs, 4K textures (about 8 minutes on 4 cores)
python shatter.py && python build.py                  # simulate the collapse, write the .blend, GLBs and manifest
python render.py views ../../docs/renders/skeleton front left back right
for k in 0 1 2 3; do node reel.mjs /tmp/reel $k 4 & done; wait; python reel.py /tmp/reel ../../docs/renders/skeleton/animations.mp4   # needs Playwright and ffmpeg
```

`skull.py`, `bones.py` and `gear.py` hold the shapes, `surface.py` the materials, `motion.py` the animation keys. `sheet.py out.png 6 walk run` makes a quick contact sheet.
