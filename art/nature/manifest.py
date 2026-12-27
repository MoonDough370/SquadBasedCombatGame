"""collects the per-group json dropped in $NATURE_TMP by the builders into game/assets/nature/manifest.json"""
import json, os, glob, sys, struct
A = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../game/assets/nature")) + "/"; T = os.environ.get("NATURE_TMP", "/tmp"); J = lambda f: json.load(open(f)); size = lambda f: os.path.getsize(A + f)
def glb(f):
    b = open(A + f, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; return json.loads(b[20:20 + n])
def item(f, node):      # measured straight from the file, so it cannot drift
    j = glb(f); m = j["meshes"][next(x for x in j["nodes"] if x["name"] == node)["mesh"]]; ac = j["accessors"]; P = [ac[p["attributes"]["POSITION"]] for p in m["primitives"]]
    return dict(tris=sum(ac[p["indices"]]["count"] for p in m["primitives"]) // 3, min=[round(min(p["min"][k] for p in P), 2) for k in range(3)], max=[round(max(p["max"][k] for p in P), 2) for k in range(3)])
def group(f, coll, radius={}):
    names = [n["name"] for n in glb(f)["nodes"]]; base = {}
    for n in names: base.setdefault(n.split("_LOD")[0], []).append(n)
    out = []
    for k, ns in base.items(): i0 = item(f, ns[0]); out.append(dict(name=k, file=f, nodes=ns, trisPerLod=[item(f, n)["tris"] for n in ns], min=i0["min"], max=i0["max"], radius=round(max(abs(v) for v in (i0["min"][0], i0["max"][0], i0["min"][2], i0["max"][2])), 2), collision=coll.get(k)))
    return out
cyl = lambda r, h: dict(shape="cylinder", radius=r, height=h); box = lambda x, y, z: dict(shape="box", size=[x, y, z])
trees = [t for k, c in dict(oak=cyl(.65, 8), birch=cyl(.25, 9), pine=cyl(.3, 12), dead=cyl(.4, 6), twisted=cyl(.55, 5), elder=cyl(1.8, 14), acacia=cyl(.35, 5)).items() for t in group(f"trees/{k}.glb", {k: c})]
for t in trees: t["materials"] = dict(LOD0=[t["name"] + "_bark", t["name"] + "_leaf"], LOD1=[t["name"] + "_bark", t["name"] + "_leaf"], LOD2=[t["name"] + "_impostor"]); t["lodDistances"] = [0, 45, 110] if t["name"] != "elder" else [0, 80, 180]
m = dict(units="metres, Y up, origin at ground centre", ground=dict(tileMetres=4, sets={k: {s: f"ground/{k}_{s}.jpg" for s in "cnh"} for k in "meadow drygrass forest mud rock snow sand ash cobble".split()}, maps=dict(c="albedo sRGB 1024", n="normal OpenGL +Y 1024 4:4:4 linear", h="height 512 grey linear")),
    cover=dict(atlas="cover.webp", atlasNote="same image is embedded in cover.glb", items=group("cover.glb", {})), trees=trees, rocks=group("rocks.glb", dict(boulder_a=cyl(.95, 1.4), boulder_b=cyl(1.4, 1.9), boulder_c=cyl(.75, 1.8), boulder_d=cyl(1.6, 1.8), slab_a=box(3.2, .7, 2.2), slab_b=cyl(.8, 2.8), cliff_a=box(11.5, 8, 4), cliff_b=box(10, 11, 4))),
    bushes=group("bushes.glb", dict(log=box(4.2, .65, .7), stump=cyl(.4, .6))), mountains=group("mountains.glb", {}), sky="sky/sky.json",
    vertexColor=dict(foliage="COLOR_0 on cover, trees and bushes.glb is data, not tint: R wind weight 0..1, G ambient occlusion, B random phase. Set material.vertexColors=false and use art/nature/viewer/foliage.js", rocks="COLOR_0 on rocks.glb is an ordinary tint (AO + edge wear), use as is"), foliageMaterials="*_leaf, *_impostor, cover, bush_leaf (alphaTest .4, double sided, normals authored for both faces)")
tot = 0; files = {}
for r, _, fs in os.walk(A):
    for f in fs:
        if f != "manifest.json": p = os.path.relpath(os.path.join(r, f), A); files[p] = size(p); tot += files[p]
m["files"] = dict(sorted(files.items())); m["totalBytes"] = tot; json.dump(m, open(A + "manifest.json", "w"), indent=1); print(round(tot / 1e6, 2), "MB")
for g in ("cover", "trees", "rocks", "bushes", "mountains"):
    for i in (m[g]["items"] if g == "cover" else m[g]): print(g, i["name"], i["trisPerLod"], i["min"], i["max"])
