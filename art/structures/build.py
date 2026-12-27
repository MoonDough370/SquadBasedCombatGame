"""Rebuild everything: python build.py [textures|castle|siege|props|village|banners|mapset|manifest ...] (no argument = all, about 1.5 minutes)."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.abspath(f'{HERE}/../../game/assets/structures'); TEX = f'{HERE}/tex_cache'
STEPS = ['textures', 'maptex', 'emblems', 'castle', 'siege', 'props', 'village', 'banners', 'mapset']


def manifest():
    import castle
    items = {}
    for f in ('castle', 'siege', 'props', 'village', 'banners', 'map'): items.update(json.load(open(f'{TEX}/manifest_{f}.json')))
    fac = ['ashkeep', 'halftusk', 'sylvan', 'khazdur', 'hollow', 'horned', 'free']
    m = dict(version=1, units='metres; Y up, front faces +Z, origin at ground centre unless "pivot" says otherwise. Map miniatures are in map units.',
             lod='Top-level nodes <name>_LOD0 / <name>_LOD1. Child nodes keep their bare name under LOD0 (ram_log) and get _LOD1 under LOD1 (ram_log_LOD1).',
             kit_grid=castle.GRID,
             materials=dict(vertexColors='COLOR_0 = baked AO + ground grime + colour variation (linear); multiply with base colour, GLTFLoader does this by default. Exception: banner_cloth, where COLOR_0.r is the flutter weight.',
                            sharing='Materials named rubble, stone, trim, slate, thatch, plaster, fabric, rock are the same texture set in every GLB (some at lower resolution): keep the first of each name and dispose the others to save video memory and draw calls.',
                            extensions=['KHR_mesh_quantization (byte normals only; native in GLTFLoader, no decoder)', 'EXT_texture_webp (banner cloth only)']),
             factions={f: dict(banner=f'banner_{f}.webp', emblem=f'emblem_{f}.webp', **({'map_town': f'map_town_{f}'} if f != 'free' else {})) for f in fac}, items=items)
    json.dump(m, open(f'{OUT}/manifest.json', 'w'), separators=(',', ':')); print('manifest', len(items), 'items', os.path.getsize(f'{OUT}/manifest.json'), 'bytes')


if __name__ == '__main__':
    todo = sys.argv[1:] or STEPS + ['manifest']
    for s in todo:
        if s == 'manifest': manifest()
        else: print('==', s, flush=True); subprocess.run([sys.executable, f'{HERE}/{s}.py'], check=True, cwd=HERE)
