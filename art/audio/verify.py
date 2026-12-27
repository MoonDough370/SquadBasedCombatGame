"""Decode the shipped MP3s and check: index vs audio alignment, silence between sprites, clipping, edge clicks, loop seams, budget."""
import json
from dsp import *
J = json.load(open(os.path.join(OUT, "sfx.json"))); bad = []; cache = {}
def get(f, ch=1):
    if f not in cache: cache[f] = decode(os.path.join(OUT, f), ch)
    return cache[f]
for k, e in J.items():
    if e["loop"] or e["cat"] == "music":
        x = get(e["file"], 2 if e["cat"] == "music" else 1); x = x if x.ndim == 2 else x[:, None]; pk = np.abs(x).max(); msg = ""
        if e["loop"]:
            a, b = int(round(e["loopStart"] * SR)), int(round(e["loopEnd"] * SR)); w = N(.03); A, B = x[a - w:a + w], x[b - w:b + w]; rms = np.sqrt((A ** 2).mean()); d = np.sqrt(((A - B) ** 2).mean()); jump = np.abs(x[b - 1] - x[a]).max(); typ = np.abs(np.diff(x[a - 2000:a + 2000], axis=0)).max()
            msg = f"seam err {20*np.log10(d/rms+1e-9):6.1f} dB  step {jump:.4f} (local max step {typ:.4f})"
            if jump > typ * 1.5 or d > rms * .5: bad.append((k, "seam"))
        print(f"{k:16s} pk {20*np.log10(pk):5.1f} dB  LUFS {lufs(x)[0]:6.1f}  {msg}")
        if pk >= 1: bad.append((k, "clip", pk))
        continue
    x = get(e["file"]); ref = None
    for v in e["vars"]:
        s, n = N(v["start"]), N(v["dur"]); y = x[s:s + n]; src = np.load(os.path.join(CACHE, "sfx." + v["name"].rsplit("_", 1)[0] + "." + v["name"].rsplit("_", 1)[1] + ".npy")); m = min(N(1), n)
        c = ss.fftconvolve(x[s - N(.05):s + m + N(.05)], src[:m][::-1], "valid"); off = int(np.argmax(np.abs(c))) - N(.05); pre = np.abs(x[s - N(.10):s - N(.03)]).max()
        if abs(off) > 3: bad.append((v["name"], "offset", off))
        if pre > .004: bad.append((v["name"], "bleed", round(float(pre), 4)))
        if np.abs(y).max() >= .999: bad.append((v["name"], "clip", float(np.abs(y).max())))
        if max(abs(src[0]), abs(src[-1])) > .003: bad.append((v["name"], "edge"))
print(sum(len(e.get("vars", [])) for e in J.values()), "sprites;", len(J), "names; total %.2f MB" % (sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) / 1e6)); print("PROBLEMS:", bad or "none")
