"""Minimal, dependency-free GLB writer: plain accessors, embedded JPEG / WebP, u8 vertex colours, u16 indices."""
import json, struct, io, os
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

def jpg(a, q=85, ss=2):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q, subsampling=ss, optimize=True); return ("image/jpeg", b.getvalue())
def webp(a, q=82):
    b = io.BytesIO(); Image.fromarray(a).save(b, "WEBP", quality=q, alpha_quality=88, method=6, exact=True); return ("image/webp", b.getvalue())

def bleed(rgba, thr=20):
    """push opaque colour out into transparent texels (nearest, then softened) so mips never pull in background"""
    a = rgba[..., 3]; ok = a > thr; idx = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    o = rgba.copy(); f = rgba[..., :3][idx[0], idx[1]].astype(np.float32)
    from scipy.ndimage import gaussian_filter
    s = np.stack([gaussian_filter(f[..., i], 5) for i in range(3)], -1); o[..., :3] = np.where(ok[..., None], rgba[..., :3], s); return o

class Glb:
    def __init__(s):
        s.bin = bytearray(); s.views = []; s.acc = []; s.images = []; s.textures = []; s.materials = []; s.meshes = []; s.nodes = []; s.ext = set()
    def _view(s, data, target=None):
        while len(s.bin) % 4: s.bin.append(0)
        v = dict(buffer=0, byteOffset=len(s.bin), byteLength=len(data)); s.bin += data
        if target: v["target"] = target
        s.views.append(v); return len(s.views) - 1
    def _acc(s, a, typ, ct, target, norm=False, mm=False):
        d = dict(bufferView=s._view(a.tobytes(), target), componentType=ct, count=len(a), type=typ)
        if norm: d["normalized"] = True
        if mm: d["min"] = a.min(0).tolist(); d["max"] = a.max(0).tolist()
        s.acc.append(d); return len(s.acc) - 1
    def texture(s, img, wrap=10497):
        mime, data = img; s.images.append(dict(mimeType=mime, bufferView=s._view(data))); i = len(s.images) - 1
        smp = 0 if wrap == 10497 else 1
        if mime == "image/webp": s.ext.add("EXT_texture_webp"); s.textures.append(dict(sampler=smp, extensions=dict(EXT_texture_webp=dict(source=i))))
        else: s.textures.append(dict(sampler=smp, source=i))
        return len(s.textures) - 1
    def material(s, name, color=None, normal=None, orm=None, rough=.9, mask=None, double=False, nscale=1.0, base=(1, 1, 1, 1)):
        p = dict(roughnessFactor=rough if orm is None else 1.0, metallicFactor=0.0 if orm is None else 1.0, baseColorFactor=list(base)); m = dict(name=name, pbrMetallicRoughness=p)
        if color is not None: p["baseColorTexture"] = dict(index=color)
        if normal is not None: m["normalTexture"] = dict(index=normal, scale=nscale)
        if orm is not None: p["metallicRoughnessTexture"] = dict(index=orm); m["occlusionTexture"] = dict(index=orm)
        if mask is not None: m["alphaMode"] = "MASK"; m["alphaCutoff"] = mask
        if double: m["doubleSided"] = True
        s.materials.append(m); return len(s.materials) - 1
    def node(s, name, prims, extras=None):
        """prims: list of dict(pos, nrm, uv, col(u8 rgba) optional, idx, mat)"""
        out = []
        for p in prims:
            n = np.asarray(p["nrm"], np.float32); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            at = dict(POSITION=s._acc(np.asarray(p["pos"], np.float32), "VEC3", 5126, 34962, mm=True), NORMAL=s._acc(n.astype(np.float32), "VEC3", 5126, 34962))
            if p.get("uv") is not None: at["TEXCOORD_0"] = s._acc(np.asarray(p["uv"], np.float32), "VEC2", 5126, 34962)
            if p.get("col") is not None: at["COLOR_0"] = s._acc(np.asarray(p["col"], np.uint8), "VEC4", 5121, 34962, norm=True)
            ix = np.asarray(p["idx"]).reshape(-1); big = len(p["pos"]) > 65535
            out.append(dict(attributes=at, indices=s._acc(ix.astype(np.uint32 if big else np.uint16), "SCALAR", 5125 if big else 5123, 34963), material=p["mat"]))
        s.meshes.append(dict(name=name, primitives=out)); nd = dict(name=name, mesh=len(s.meshes) - 1)
        if extras: nd["extras"] = extras
        s.nodes.append(nd)
    def save(s, path):
        while len(s.bin) % 4: s.bin.append(0)
        j = dict(asset=dict(version="2.0", generator="warhost art/nature"), scene=0, scenes=[dict(nodes=list(range(len(s.nodes))))], nodes=s.nodes, meshes=s.meshes, accessors=s.acc, bufferViews=s.views, buffers=[dict(byteLength=len(s.bin))])
        if s.materials: j["materials"] = s.materials
        if s.images: j["images"] = s.images; j["textures"] = s.textures; j["samplers"] = [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497), dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)]
        if s.ext: j["extensionsUsed"] = sorted(s.ext); j["extensionsRequired"] = sorted(s.ext)
        t = json.dumps(j, separators=(",", ":")).encode(); t += b" " * (-len(t) % 4)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(t) + 8 + len(s.bin))); f.write(struct.pack("<II", len(t), 0x4E4F534A)); f.write(t); f.write(struct.pack("<II", len(s.bin), 0x004E4942)); f.write(bytes(s.bin))
        return os.path.getsize(path)

def tris(prims): return int(sum(np.asarray(p["idx"]).size // 3 for p in prims))
