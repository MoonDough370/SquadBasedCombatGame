"""Minimal GLB 2.0 writer (plain float attributes, ubyte COLOR_0, embedded JPEG/WebP) + manifest helper."""
import json, struct, os, io
import numpy as np, cv2
from PIL import Image
from kit import TEX, HERE
OUTDIR = os.path.abspath(f'{HERE}/../../game/assets/structures')
BYTE_NORMALS = True      # KHR_mesh_quantization for normals only (native in three.js, no decoder); False = plain float normals


def enc(path, size=None, q=85, fmt='JPEG'):
    im = Image.open(path) if not isinstance(path, Image.Image) else path
    if size and im.size[0] != size: im = im.resize((size, im.size[1] * size // im.size[0]), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, fmt, quality=q, **({'optimize': True, 'subsampling': 2} if fmt == 'JPEG' else {'method': 6})); return b.getvalue()


class Writer:
    def __init__(s, tex=None):
        s.buf = bytearray(); s.g = dict(asset=dict(version='2.0', generator='warhost structures kit'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], accessors=[], bufferViews=[],
                                        samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497), dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)]); s.mats = {}; s.tex = tex or {}

    def view(s, b, target=None):
        while len(s.buf) % 4: s.buf.append(0)
        v = dict(buffer=0, byteOffset=len(s.buf), byteLength=len(b)); s.buf += b
        if target: v['target'] = target
        s.g['bufferViews'].append(v); return len(s.g['bufferViews']) - 1

    def acc(s, a, ctype, typ, target, norm=False, mm=False):
        d = dict(bufferView=s.view(a.tobytes(), target), componentType=ctype, count=len(a), type=typ)
        if norm: d['normalized'] = True
        if mm: d['min'] = [float(x) for x in a.min(0)]; d['max'] = [float(x) for x in a.max(0)]
        s.g['accessors'].append(d); return len(s.g['accessors']) - 1

    def image(s, data, mime, sampler=0):
        s.g['images'].append(dict(bufferView=s.view(data), mimeType=mime)); t = dict(source=len(s.g['images']) - 1, sampler=sampler)
        if mime == 'image/webp': t = dict(sampler=sampler, extensions=dict(EXT_texture_webp=dict(source=t['source']))); s.ext('EXT_texture_webp')
        s.g['textures'].append(t); return len(s.g['textures']) - 1

    def ext(s, n):
        for k in ('extensionsUsed', 'extensionsRequired'):
            if n not in s.g.setdefault(k, []): s.g[k].append(n)

    def material(s, name):
        if name in s.mats: return s.mats[name]
        o = dict(base=1024, normal=1024, orm=512, q=78, nq=74) | s.tex.get(name, {}); src = o.get('src', name); m = dict(name=name, pbrMetallicRoughness=dict(metallicFactor=1., roughnessFactor=1.)); clamp = 1 if o.get('clamp') else 0
        if o.get('alpha'): m['pbrMetallicRoughness']['baseColorTexture'] = dict(index=s.image(enc(o['basefile'], None, o['q'], 'WEBP'), 'image/webp', clamp)); m['alphaMode'] = 'MASK'; m['alphaCutoff'] = .5
        else: m['pbrMetallicRoughness']['baseColorTexture'] = dict(index=s.image(enc(o.get('basefile', f'{TEX}/{src}_base.png'), o['base'], o['q']), 'image/jpeg', clamp))
        if o['normal']: m['normalTexture'] = dict(index=s.image(enc(o.get('normalfile', f'{TEX}/{src}_normal.png'), o['normal'], o['nq']), 'image/jpeg', clamp))
        if o['orm']:
            i = s.image(enc(o.get('ormfile', f'{TEX}/{src}_orm.png'), o['orm'], 80), 'image/jpeg', clamp); m['pbrMetallicRoughness']['metallicRoughnessTexture'] = dict(index=i); m['occlusionTexture'] = dict(index=i)
        else: m['pbrMetallicRoughness'].update(metallicFactor=0., roughnessFactor=.9)
        if o.get('emissive'): m['emissiveTexture'] = dict(index=s.image(enc(f'{TEX}/{src}_emissive.png', 512, 82), 'image/jpeg')); m['emissiveFactor'] = [1., 1., 1.]
        if o.get('double'): m['doubleSided'] = True
        s.g['materials'].append(m); s.mats[name] = len(s.g['materials']) - 1; return s.mats[name]

    def node(s, d, name=None, parent_t=(0, 0, 0), rename=None):
        n = dict(name=name or d['name']); t = [round(float(a - b), 5) for a, b in zip(d['t'], parent_t)]
        if any(t): n['translation'] = t
        if d['prims']:
            P = []
            for mt, X, N, uv, C, I in d['prims']:
                N = N / (np.linalg.norm(N, axis=1)[:, None] + 1e-9)
                if BYTE_NORMALS: s.ext('KHR_mesh_quantization'); na = s.acc(np.c_[np.round(N * 127).astype(np.int8), np.zeros(len(N), np.int8)], 5120, 'VEC3', 34962, True); s.g['bufferViews'][-1]['byteStride'] = 4
                else: na = s.acc(N.astype('<f4'), 5126, 'VEC3', 34962)
                uv = uv - np.floor(uv.min(0)); a = dict(POSITION=s.acc(X.astype('<f4'), 5126, 'VEC3', 34962, mm=True), NORMAL=na, TEXCOORD_0=s.acc(uv.astype('<f4'), 5126, 'VEC2', 34962), COLOR_0=s.acc(C, 5121, 'VEC4', 34962, True))
                ix = I.ravel(); ix = ix.astype('<u2') if len(X) < 65535 else ix.astype('<u4'); P.append(dict(attributes=a, indices=s.acc(ix, 5123 if ix.dtype.itemsize == 2 else 5125, 'SCALAR', 34963), material=s.material(mt)))
            s.g['meshes'].append(dict(name=n['name'], primitives=P)); n['mesh'] = len(s.g['meshes']) - 1
        s.g['nodes'].append(n); i = len(s.g['nodes']) - 1
        if d['children']: n['children'] = [s.node(c, (rename or {}).get(c['name'], c['name']), d['t']) for c in d['children']]
        return i

    def add(s, d, name, rename=None): s.g['scenes'][0]['nodes'].append(s.node(d, name, rename=rename))

    def write(s, path):
        while len(s.buf) % 4: s.buf.append(0)
        s.g['buffers'] = [dict(byteLength=len(s.buf))]
        g = {k: v for k, v in s.g.items() if v != []}
        j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
        with open(path, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(s.buf)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(s.buf), 0x004E4942) + s.buf)
        return os.path.getsize(path)


def bounds(d):
    X = [p[1] for p in d['prims']] + [p[1] + np.array(c['t']) for c in d['children'] for p in c['prims']]; X = np.concatenate(X); return X.min(0), X.max(0)


def build(file, items, tex=None, only=None):
    """items: name -> (fn(name, L) -> Model, info dict). Writes <file>.glb + manifest fragment."""
    from kit import finalize
    import time
    w = Writer(tex); man = {}; os.makedirs(OUTDIR, exist_ok=True)
    for name, (fn, info) in items.items():
        if only and name not in only: continue
        t = time.time(); e = dict(file=f'{file}.glb', nodes=[], tris=[]); info = dict(info); lods = info.pop('lods', 2)
        for L in range(lods):
            m = fn(name, L); d = finalize(m); ren = {c['name']: c['name'] if L == 0 else f"{c['name']}_LOD{L}" for c in d['children']}; w.add(d, f'{name}_LOD{L}', ren); e['nodes'].append(f'{name}_LOD{L}'); e['tris'].append(d['total'])
            if L == 0:
                lo, hi = bounds(d); e['bounds'] = dict(min=[round(float(x), 2) for x in lo], max=[round(float(x), 2) for x in hi]); e['radius'] = round(float(np.linalg.norm(np.maximum(abs(lo), abs(hi))[[0, 2]])), 2)
                if d['children']: e['children'] = {c['name']: dict(pivot=[round(float(x), 3) for x in c['t']]) for c in d['children']}
        e['drawcalls'] = sum(len(q['prims']) for q in [d] + d['children']); e.update(info); man[name] = e; print(f"{name:16s} tris {e['tris']}  size {[round(float(b - a), 1) for a, b in zip(lo, hi)]}  prims {e['drawcalls']}  {time.time() - t:.1f}s", flush=True)
    out = f'{OUTDIR}/{file}.glb' if not only else f'{TEX}/{file}_partial.glb'; n = w.write(out); print(out, round(n / 1e6, 2), 'MB', {m['name']: 0 for m in w.g['materials']}.keys())
    if not only: json.dump(man, open(f'{TEX}/manifest_{file}.json', 'w'))
    return out
