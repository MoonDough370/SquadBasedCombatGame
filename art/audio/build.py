"""Build all audio.  python build.py [sfx] [loops] [music | music_<name> ...] [pack]   (no args = everything)
Renders are cached as .npy in $WARHOST_AUDIO_CACHE; `pack` encodes the cache to MP3 and writes sfx.json / manifest.json."""
import sys, json, glob
from dsp import *

GAP = .15
GROUPS = [("sfx_1.mp3", ("combat", "move", "ui", "order")), ("sfx_2.mp3", ("voice",)), ("sfx_3.mp3", ("creature", "crowd", "siege", "magic", "horn", "ambient"))]
SFX_ENC = ("-q:a", "5.3"); MUSIC_ENC = ("-b:a", "112k", "-joint_stereo", "1")
MUSIC_META = {"music_menu": .7, "music_map": .6, "music_battle_1": .65, "music_battle_2": .65, "music_victory": .8, "music_defeat": .75}
cp = lambda k: os.path.join(CACHE, k + ".npy")


def do_sfx():
    import sfx
    for k, s in sfx.REG.items():
        for i in range(s["n"]): np.save(cp(f"sfx.{k}.{i+1}"), sfx.render(k, i).astype(np.float32))


def do_loops():
    import ambience as A
    for k in A.LOOPS: y, a, b = A.render_loop(k); np.save(cp("loop." + k), y.astype(np.float32)); json.dump([a, b], open(cp("loop." + k) + ".json", "w"))


def do_music(names):
    import music as M
    for k in names: y, a, b = M.PIECES[k](); np.save(cp(k), y.astype(np.float32)); json.dump([a, b], open(cp(k) + ".json", "w")); print(k, round(len(y) / SR, 2), "s", [round(v, 1) for v in lufs(y)], flush=True)


def pack():
    import sfx, ambience as A
    J = {}; files = {}
    for fn, cats in GROUPS:
        parts = [np.zeros(N(GAP))]; pos = N(GAP)
        for k, s in sfx.REG.items():
            if s["cat"] not in cats: continue
            v = []
            for i in range(s["n"]):
                x = np.load(cp(f"sfx.{k}.{i+1}")); v.append(dict(name=f"{k}_{i+1}", start=round(pos / SR, 4), dur=round(len(x) / SR, 4))); parts += [x, np.zeros(N(GAP))]; pos += len(x) + N(GAP)
            J[k] = dict(file=fn, start=v[0]["start"], dur=v[0]["dur"], cat=s["cat"], gain=s["gain"], pitchVar=s["pitch"], refDist=round(3.0 * s["dist"], 1), loop=False, vars=v)
        x = np.concatenate(parts)
        for _ in range(4):   # MP3 can overshoot on spiky sounds: trim only the offenders
            encode(x, os.path.join(OUT, fn), SFX_ENC, 16500); d = decode(os.path.join(OUT, fn)); hot = 0
            for k in J:
                if J[k]["file"] != fn: continue
                for v in J[k]["vars"]:
                    a, b = N(v["start"]), N(v["start"] + v["dur"]); m = np.abs(d[a:b]).max()
                    if m > .97: x[a:b] *= .94 / m; hot += 1
            if not hot: break
        files[fn] = dict(kind="sprite", dur=round(pos / SR, 2))
    for k, s in A.LOOPS.items():
        y = np.load(cp("loop." + k)); a, b = json.load(open(cp("loop." + k) + ".json")); fn = k + ".mp3"; encode(y, os.path.join(OUT, fn), ("-b:a", s["kbps"]), s["lowpass"])
        J[k] = dict(file=fn, start=0, dur=round(len(y) / SR, 4), cat=s["kind"], gain=s["gain"], loop=True, loopStart=round(a, 5), loopEnd=round(b, 5)); files[fn] = dict(kind="loop", dur=round(len(y) / SR, 2))
    for k, g in MUSIC_META.items():
        y = np.load(cp(k)); a, b = json.load(open(cp(k) + ".json")); fn = k + ".mp3"; encode(y, os.path.join(OUT, fn), MUSIC_ENC, 16500)
        J[k] = dict(file=fn, start=0, dur=round(len(y) / SR, 4), cat="music", gain=g, loop=a is not None, **(dict(loopStart=round(a, 5), loopEnd=round(b, 5)) if a is not None else {})); files[fn] = dict(kind="music", dur=round(len(y) / SR, 2))
    tot = 0
    for f in files: files[f]["bytes"] = os.path.getsize(os.path.join(OUT, f)); tot += files[f]["bytes"]
    json.dump(J, open(os.path.join(OUT, "sfx.json"), "w"), separators=(",", ":")); json.dump(dict(area="audio", index="sfx.json", totalBytes=tot, sampleRate=SR, files=files, sounds=sorted(J)), open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    for f, v in files.items(): print(f"{f:24s}{v['dur']:8.1f}s {v['bytes']/1e3:8.0f} kB")
    print("TOTAL %.2f MB" % (tot / 1e6))


if __name__ == "__main__":
    a = sys.argv[1:] or ["sfx", "loops", "music", "pack"]
    if "sfx" in a: do_sfx()
    if "loops" in a: do_loops()
    m = list(MUSIC_META) if "music" in a else [k for k in a if k.startswith("music_")]
    if m: do_music(m)
    if "pack" in a: pack()
