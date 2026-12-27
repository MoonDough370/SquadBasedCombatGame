"""The score: six original pieces, written as note text and rendered with inst.py.
Main theme ("The Warhost"): rising fifth D-A, falling step back, reaching to F over bVI-bVII-i.
menu states it on solo cello; battle_1 gallops it in 12/8; battle_2 bends its fifth leap into Phrygian;
victory turns it major; defeat lets it sink."""
import itertools, re, sys, time
from inst import *

PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
def pitch(s):
    m = re.match(r"([A-G])([#b]*)(-?\d)$", s); return PC[m[1]] + m[2].count("#") - m[2].count("b") + 12 * (int(m[3]) + 1)
def chord(s):
    """'Bb', 'F/A', 'Asus' -> (bass pc, [pcs])"""
    a, _, b = s.partition("/"); m = re.match(r"([A-G][#b]*)(m7|m|sus|5|7|)$", a); rt = pitch(m[1] + "4") % 12
    iv = {"": (0, 4, 7), "m": (0, 3, 7), "sus": (0, 5, 7), "5": (0, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10)}[m[2]]; return (pitch(b + "4") % 12 if b else rt), [(rt + i) % 12 for i in iv]


class Piece:
    def __init__(s, name, bpm, beats, tail=5.0):
        s.name, s.beats = name, beats; s.L = round(beats * 60 / bpm * SR / 1152) * 1152 / SR; s.spb = s.L / beats;   # loop = whole MP3 frames
        s.n = N(s.L + tail); s.r = rng_for("music_" + name); s.tr = {}

    def put(s, track, x, t, g=1.0):
        """t in seconds"""
        b = s.tr.setdefault(track, np.zeros((s.n, 2))); x = pan(x, 0) if x.ndim == 1 else x; i = max(0, N(t)); e = min(s.n, i + len(x)); b[i:e] += g * x[: e - i]

    def hum(s, ms=7): return s.r.normal() * ms / 1000

    def notes(s, text, beat=0.0, tr=0, vel=.8, leg=1.0, arc=None):
        """'D4:1 A4:2 r:.5' -> [(midi, start s, dur s, vel)]; '!' accents; arc(beat)->gain"""
        out = []; b = beat
        for tok in text.replace("|", " ").split():
            p, _, d = tok.partition(":"); d = float(d or 1); acc = p.endswith("!"); p = p.rstrip("!")
            if p != "r": out.append((pitch(p) + tr, b * s.spb, d * s.spb * leg, min(1.0, vel * (1.15 if acc else 1) * (arc(b) if arc else 1))))
            b += d
        return out

    def prog(s, text, beat=0.0, tr=0):
        """'Dm:4 Bb:2' -> [(start beat, beats, bass pc, pcs)]"""
        out = []; b = beat
        for tok in text.replace("|", " ").split(): c, _, d = tok.partition(":"); d = float(d or 4); ba, p = chord(c); out.append((b, d, (ba + tr) % 12, [(q + tr) % 12 for q in p])); b += d
        return out

    def voicing(s, prog, lo, hi, k):
        """Smooth voice leading: choose k notes in range covering the chord with least motion."""
        res, prev = [], None
        for (b, d, ba, pcs) in prog:
            pool = [m for m in range(lo, hi + 1) if m % 12 in pcs]; best = None
            for c in itertools.combinations(pool, k):
                miss = len(set(pcs[:3]) - {x % 12 for x in c}); gap = sum(max(0, c[i + 1] - c[i] - 9) + (3 if c[i + 1] - c[i] < 3 else 0) for i in range(k - 1))
                cost = 9 * miss + 1.2 * gap + (sum(abs(x - y) for x, y in zip(c, prev)) if prev else abs(np.mean(c) - (lo + hi) / 2) * 2)
                if best is None or cost < best[0]: best = (cost, c)
            prev = best[1]; res.append((b, d, prev))
        return res

    def pad(s, track, prog, lo, hi, k, fn, vel=.6, arc=None, leg=1.0):
        for (b, d, c) in s.voicing(prog, lo, hi, k):
            for j, m in enumerate(c): s.put(track, fn(m, d * s.spb * leg, vel * (arc(b + d / 2) if arc else 1), j / max(1, k - 1) * 2 - 1), max(0, b * s.spb + s.hum(10)))

    def bass(s, track, prog, lo, fn, vel=.7, arc=None):
        for (b, d, ba, _) in prog: m = lo + (ba - lo) % 12; s.put(track, fn(m, d * s.spb, vel * (arc(b) if arc else 1)), b * s.spb)

    def hits(s, track, start, pattern, unit, fn, reps=1, span=None, arc=None, ms=6):
        """pattern: [(pos in units, vel)] or string of digits/dots"""
        if isinstance(pattern, str): p = [(i, int(ch) / 9) for i, ch in enumerate(pattern.replace(" ", "")) if ch != "."]; L = len(pattern.replace(" ", ""))
        else: p, L = pattern, span
        for q in range(reps):
            for (i, v) in p:
                b = start + (q * L + i) * unit; s.put(track, fn(v * (arc(b) if arc else 1) * s.r.uniform(.9, 1.05)), max(0, b * s.spb + s.hum(ms)))

    def mix(s, plan, wet=.30, hall=None):
        """plan: {track: (loudest-momentary LUFS, reverb send dB, eq function or None)}. Levels are set by
        measured loudness, so balance does not depend on arbitrary instrument gains."""
        hall = hall or {125: 2.6, 500: 2.4, 2000: 1.9, 6000: 1.1, 12000: .6}; ir = make_ir(hall, 3.2, rng_for("hall"), True, .022, er=[(.013, .10, 6000), (.021, .09, 5000), (.034, .08, 5000), (.049, .06, 4000), (.071, .05, 3500)])
        dry = np.zeros((s.n, 2)); snd = np.zeros((s.n, 2))
        for k, b in s.tr.items():
            lv, sd, eq = plan[k]; x = eq(b) if eq else b; g = db(lv - lufs(x)[1]); dry += x * g; snd += x * g * db(sd)
        w = conv(hp(snd, 140), ir)[: s.n]; return dry + w

    def master(s, x, target=-14.0, loop=True, pre=4.0, post=.35, low=0.0, top=0.0):
        n = N(s.L); x = shelf(shelf(x, 85, low, False), 2200, top)
        if loop:   # clean start; [pre, pre+L) is the loop, whose head already carries the previous tail
            k, q = N(pre), N(post); y = np.zeros((n + k + q, 2)); y[:n] = x[:n]; y[n:] = x[: k + q]; t = x[n:]; m = min(len(t), k + q); y[n: n + m] += t[:m]
        else: y = x
        y = hp(y, 32); y = compress(y, -20, 1.8, .03, .3); y = y / np.abs(y).max()
        for _ in range(3): y = y * db(target - lufs(y)[0]); y = limiter(1.25 * np.tanh(y / 1.25), db(-1.3), .005, .12)
        if loop:   # force sample-identical audio around both loop points
            f = N(.25); a, b = N(pre), N(pre) + n; w = .5 - .5 * np.cos(np.pi * np.arange(f) / f); y[b - f: b] = y[b - f: b] * (1 - w)[:, None] + y[a - f: a] * w[:, None]; e = min(len(y) - b, q); y[b: b + e] = y[a: a + e]
            return fade(y, .003, .02), pre, pre + n / SR
        return fade(y, .003, 1.0), None, None


THEME_A = "D3:1 A3:2 G3:.5 F3:.5 | G3:1 F3:2 D3:1 | F3:1 C4:2 Bb3:.5 A3:.5 | G3:3 A3:.5 Bb3:.5 | A3:1 D4:2 C4:.5 D4:.5 | Bb3:2 G3:1 A3:.5 Bb3:.5 | D4:1 F4:1 E4:1.5 C4:.5 | D4:3 r:1"
CH_A = "Dm:4 Bb:4 F:4 C:4 Dm:4 Gm:4 Bb:2 C:2 Dm:4"
THEME_B = "D5:1.5 C5:.5 Bb4:1 F4:1 | C5:2 A4:1 F4:1 | Bb4:1.5 A4:.5 G4:1 D5:1 | A4:3 F4:.5 G4:.5 | Bb4:1 D5:1 F5:1.5 D5:.5 | E5:1.5 D5:.5 C5:1 G5:1 | A5:2 G5:1 E5:1 | E5:2 D5:1 C#5:.9 r:.1"
CH_B = "Bb:4 F/A:4 Gm:4 Dm/F:4 Bb:4 C:4 Asus:4 A:4"
CTR_B = "D3:2 F3:2 | F3:2 C4:2 | D4:3 Bb3:1 | A3:2 D4:2 | D4:2 Bb3:2 | G3:2 C4:2 | D4:2 E4:2 | C#4:2 E4:1.5 r:.5"


def ramp(*pts): x, y = zip(*pts); return lambda b: float(np.interp(b, x, y))


def menu():
    P = Piece("menu", 74, 28 * 4); r = P.r; T = P.L + 4; bar = lambda k: (k - 1) * 4
    A1, B, A2, C = bar(3), bar(11), bar(19), bar(27); swell = ramp((0, .45), (A1, .5), (B - 8, .62), (B, .66), (A2 - 8, .8), (A2, 1.0), (C - 4, .95), (C, .5), (C + 8, .4))
    pr = P.prog("Dm:8", 0) + P.prog(CH_A, A1) + P.prog(CH_B, B) + P.prog(CH_A, A2) + P.prog("Bb:2 Gm:2 D5:4", C)
    P.pad("vla", pr, 53, 70, 3, lambda m, d, v, p: strings_note(m, d, v, r, 6, .45, .5, .35), .75, swell)
    P.bass("low", pr, 36, lambda m, d, v: strings_note(m, d, v, r, 6, .30, .5, .25), .8, swell); P.bass("sub", pr, 24 + 4, lambda m, d, v: strings_note(m, d, v, r, 3, .30, .5, .15), .8, swell)
    late = [c for c in pr if c[0] >= B]; P.pad("vln", late, 65, 82, 3, lambda m, d, v, p: strings_note(m, d, v, r, 6, .4, .5, .6), .7, swell)
    P.put("cello", solo_string(P.notes(THEME_A, A1, vel=.80, arc=ramp((A1, .85), (A1 + 24, 1.05), (B, .8))) + P.notes("D4:1.5 C4:.5 Bb3:1 G3:1 | A3:3.6 r:.4", C, vel=.62), T, r, "vc", -.12), 0)
    P.put("cello2", solo_string(P.notes(CTR_B, B, vel=.6), T, r, "vc", -.3), 0)
    P.put("fiddle", solo_string(P.notes(THEME_B, B, vel=.8, arc=ramp((B, .8), (A2 - 8, 1.1))), T, r, "vln", .18, 20), 0)
    P.put("mel_vln", solo_string(P.notes(THEME_A, A2, 12, .9), T, r, "vln", .25, 18, 6), 0); P.put("mel_vc", solo_string(P.notes(THEME_A, A2, 0, .85), T, r, "vc", -.25, 18, 4), 0)
    for (m, t, d, v) in P.notes(THEME_A, A2, 0, .72): P.put("horns", brass_note(m, d * .97, v, r, "horn", 4, .07, .2, .4), t + .012)
    for (m, t, d, v) in P.notes("D3:4 | D3:4 | C3:4 | E3:4 | F3:4 | G3:4 | F3:2 G3:2 | A3:4", A2 - 0, 0, .55): P.put("bones", brass_note(m, d, v, r, "trombone", 3, .10, .3, .3), t)
    P.pad("choir", P.prog("Dm:8", 0) + [c for c in pr if c[0] >= A1 + 16], 50, 72, 4, lambda m, d, v, p: choir_note(m, d, v, r, "a" if v > .72 else "O", 5, .5, .6), .85, swell)
    # harp arpeggios: rising-falling quavers through each bar
    for (b, d, ba, pcs) in pr:
        if b < 0 or b >= C + 4: continue
        up = [m for m in range(50, 82) if m % 12 in pcs]; seq = [38 + (ba - 38) % 12] + up[:7]; ix = [0, 1, 3, 4, 6, 5, 4, 2]
        for q in range(int(d * 2)): P.put("harp", pluck(seq[ix[q % 8] % len(seq)], 3, (.75 if q == 0 else .5) * (.6 + .5 * swell(b)), r, "harp", .35), (b + q * .5) * P.spb + abs(P.hum(6)))
    for b in (0, 8, 24, 32): P.hits("far", b, [(0, .55), (3, .30), (3.5, .42)], 1, lambda v: lp(taiko(r, 1.4, 58, v), 900), 1, 4)
    for b in range(B, A2 - 4, 4): P.hits("drums", b, [(0, .6), (1.5, .3), (2, .45), (3.5, .35)], 1, lambda v: taiko(r, 1.2, 64, v), 1, 4, ramp((B, .7), (A2, 1)))
    for q in range(24): P.put("drums", taiko(r, .7, 72, .25 + .6 * q / 24), (A2 - 4 + q / 6) * P.spb, .7)
    for b in range(A2, C - 2, 4): P.hits("drums", b, [(0, 1), (1, .35), (1.5, .55), (2, .8), (3, .45), (3.5, .6)], 1, lambda v: taiko(r, 1.3, 62, v), 1, 4)
    P.put("cym", pan(cymbal(r, 4 * P.spb, 1, True), .1), (A2 - 4) * P.spb); P.put("cym", pan(cymbal(r, 3.5, .9), -.2), A2 * P.spb); P.put("cym", pan(cymbal(r, 3, .5), .25), (A2 + 16) * P.spb); P.put("boom", boom(r, 1), A2 * P.spb); P.put("boom", boom(r, .7), (A2 + 16) * P.spb); P.put("boom", boom(r, .5), C * P.spb)
    air = lambda x: shelf(x, 6000, 3)
    return P.master(P.mix(dict(vla=(-23, -4, None), low=(-22, -9, None), sub=(-25, -14, None), vln=(-23, -4, None), cello=(-17.5, -6, lambda x: peak(x, 2500, 2, 1)), cello2=(-22, -6, None), fiddle=(-18, -6, None), mel_vln=(-18.5, -5, air), mel_vc=(-20, -6, None), horns=(-18, -4, None), bones=(-23, -5, None),
        choir=(-21, -2, None), harp=(-22, -4, air), far=(-24, 0, None), drums=(-20, -5, None), cym=(-26, -6, lambda x: hp(x, 400)), boom=(-22, -10, None))), -15)


def mapp():
    P = Piece("map", 104, 38 * 4); r = P.r; T = P.L + 4; bar = lambda k: (k - 1) * 4; I, A1, A2, B, A3, O = bar(1), bar(5), bar(13), bar(21), bar(29), bar(37)
    MEL = "B4:1 E5:1.5 F#5:.5 G5:1 | F#5:.5 E5:.5 D5:1 B4:2 | A4:1 D5:1.5 E5:.5 F#5:1 | E5:1.5 C#5:.5 A4:2 | B4:1 E5:1.5 F#5:.5 G5:1 | B5:1 A5:.5 G5:.5 D5:2 | F#5:.5 E5:.5 D5:1 C#5:.5 D5:.5 B4:1 | E5:3 r:1"
    HAR = "G4:1 B4:1.5 D5:.5 E5:1 | D5:.5 B4:.5 A4:1 G4:2 | F#4:1 A4:1.5 C#5:.5 D5:1 | C#5:1.5 A4:.5 E4:2 | G4:1 B4:1.5 D5:.5 E5:1 | G5:1 F#5:.5 E5:.5 B4:2 | D5:.5 C#5:.5 A4:1 F#4:.5 F#4:.5 D4:1 | B4:3 r:1"
    MB = "D4:1.5 B3:.5 G3:1 B3:1 | A3:2 D4:1 F#4:1 | E4:1.5 C#4:.5 A3:2 | B3:3 G3:.5 A3:.5 | B3:1 D4:1 G4:1.5 F#4:.5 | F#4:1 D4:1 A3:2 | B3:1 D4:1 F#4:1 E4:.5 D4:.5 | E4:1 F#4:2.6 r:.4"
    CA = "Em:4 Em:4 D:4 A:4 Em:4 G:4 D:2 Bm:2 Em:4"; CB = "G:4 D/F#:4 A:4 Em:4 G:4 D:4 Bm:4 Bsus:2 Bm:2"; ci = P.prog("Em:4 D:4 A:4 Em:4", I); ca = P.prog(CA, 0); pr = ci + P.prog(CA, A1) + P.prog(CA, A2) + P.prog(CB, B) + P.prog(CA, A3) + P.prog("Em:4 D:2 A:2", O)
    dyn = ramp((0, .7), (A1, .75), (A2, .85), (B - 1, .85), (B, .68), (A3 - 4, .85), (A3, 1), (O - 1, 1), (O + 8, .65))
    for (b, d, ba, pcs) in pr:     # fingerpicked lute, bass alternating, off-beat accents
        bs = 40 + (ba - 40) % 12; fifth = bs + 7 if (bs + 7) % 12 in pcs else bs + 12; tr = [m for m in range(52, 74) if m % 12 in pcs and m > bs + 2]; pat = [bs, tr[2], tr[1], tr[3], fifth, tr[2], tr[4 % len(tr)], tr[1]]; ac = [1, .5, .62, .72, .85, .5, .75, .55]
        for q in range(int(d * 2)):
            sw = .035 if q % 2 else 0; P.put("lute", pluck(pat[q % 8], 2.2, ac[q % 8] * dyn(b) * r.uniform(.9, 1.05), r, "lute", -.28), (b + q * .5 + sw) * P.spb + abs(P.hum(5)))
            if A2 <= b < B or A3 <= b < O:
                if q % 2 == 1: [P.put("citole", pluck(m, .8, .55 * dyn(b), r, "citole", .4), (b + q * .5 + sw) * P.spb + k * .011) for k, m in enumerate(tr[-3:])]
        if b >= A1: P.put("bass", pluck(bs - 12 if bs > 43 else bs, d * P.spb, .9 * dyn(b), r, "bass"), b * P.spb); P.put("bass", pluck(fifth - 12, P.spb * 1.5, .6 * dyn(b), r, "bass"), (b + min(d - .5, 2.5)) * P.spb)
    P.put("flute", flute_line(P.notes(MEL, A1, 0, .8) + P.notes(HAR, A2, 0, .55) + P.notes(MEL, A3, 0, .85) + P.notes("B4:1 E5:3 | D5:2 C#5:1 B4:.7 r:.3", O, 0, .55), T, r, .2), 0)
    P.put("fiddle", solo_string(P.notes(MEL, A2, 0, .82) + P.notes(HAR, A3, 0, .68), T, r, "vln", -.2, 17, porta=.035), 0); P.put("cello", solo_string(P.notes(MB, B, 0, .8), T, r, "vc", -.05, 20), 0)
    mid = [c for c in pr if A2 <= c[0]]; P.pad("strings", mid, 55, 76, 4, lambda m, d, v, p: strings_note(m, d, v, r, 6, .30, .45, .6), .62, dyn); P.bass("vc", mid, 40, lambda m, d, v: strings_note(m, d, v, r, 5, .2, .4, .2), .6, dyn)
    P.pad("choir", [c for c in pr if B <= c[0] < O], 52, 71, 3, lambda m, d, v, p: choir_note(m, d, v, r, "u" if v < .6 else "O", 5, .4, .5), .72, dyn)
    dum = lambda v: pan(frame(r, v, "dum"), -.05); tek = lambda v: pan(frame(r, v, "tek"), .12); ka = lambda v: pan(frame(r, v, "ka"), .18)
    for (a, e, g) in ((I + 8, A1, .7), (A1, A2, .8), (A2, B, .95), (B, B + 16, .5), (B + 16, A3, .8), (A3, O, 1.05), (O, O + 8, .65)):
        for b in range(a, e, 4): P.hits("dum", b, "8..3 ..7. 8.6. ....", .25, dum, arc=lambda b: g); P.hits("tek", b, ".... 7..3 ..2. 7.35", .25, tek, arc=lambda b: g); P.hits("tek", b, "..2. ..2. .2.. ..2.", .25, ka, arc=lambda b: g)
        if g > .75: P.hits("shk", a, "7363", .25, lambda v: pan(shaker(r, v), .45), (e - a))
        if g > .9: P.hits("shk", a, "..5.", .5, lambda v: pan(jing(r, v), -.45), (e - a) // 2)
    P.put("cym", pan(cymbal(r, 4 * P.spb, .8, True), 0), (A3 - 4) * P.spb); P.put("cym", cymbal(r, 2.5, .5), A3 * P.spb); P.hits("deep", A3, [(0, .8), (10, .5)], 1, lambda v: taiko(r, 1.2, 60, v), 2, 16); P.hits("deep", B, [(0, .6)], 1, lambda v: taiko(r, 1.2, 60, v), 4, 8)
    return P.master(P.mix(dict(lute=(-19, -8, lambda x: peak(x, 3000, 2, 1)), citole=(-25, -8, None), bass=(-21, -14, None), flute=(-18.5, -5, None), fiddle=(-19, -6, None), cello=(-18, -5, None), strings=(-23, -4, None), vc=(-24, -8, None), choir=(-23, -2, None), dum=(-20, -9, None), tek=(-23, -8, None), shk=(-29, -10, None),
        cym=(-28, -6, lambda x: hp(x, 500)), deep=(-23, -5, None)), hall={125: 1.8, 500: 1.7, 2000: 1.4, 6000: .9, 12000: .5}), -15)


def gallop(text):
    """4/4 theme -> 12/8: crotchet = 3 quavers, quaver pairs become long-short (2+1). Units: quavers."""
    out = []; half = 0; pos = 0.0
    for tok in text.replace("|", " ").split():
        p, _, d = tok.partition(":"); d = float(d); a = pos * 3; q = lambda x: np.floor(x) * 3 + (2 if x % 1 else 0); e = pos + d; out.append(f"{p}:{q(e) - q(pos)}"); pos = e
    return " ".join(out)


def battle1():
    P = Piece("battle_1", 126 * 3, 48 * 12); r = P.r; T = P.L + 4; bar = lambda k: (k - 1) * 12; I, A1, A2, B, K, C, F = bar(1), bar(5), bar(13), bar(21), bar(29), bar(33), bar(41)
    x3 = lambda s: " ".join(f"{t.split(':')[0]}:{float(t.split(':')[1]) * 3}" for t in s.split()); cha, chb = x3(CH_A), x3(CH_B); fin = x3("Dm:4 Bb:4 F:4 C:4 Dm:4 Gm:4 Bb:2 C:2 A:4")
    pr = P.prog("Dm:48", I); pr = P.prog("Dm:12 Dm:12 Bb:12 A:12", I) + P.prog(cha, A1) + P.prog(cha, A2) + P.prog(chb, B) + P.prog("Dm:12 Eb:12 Dm:12 C:12", K) + P.prog(cha, C, 3) + P.prog(fin, F)
    dyn = ramp((0, .6), (A1, .75), (A2, .88), (B - 1, .9), (B, .75), (K - 1, .95), (K, .6), (C - 1, .9), (C, 1), (P.beats, 1)); q8 = P.spb
    G = gallop(THEME_A); GB = gallop(THEME_B)
    # ostinati: celli/basses gallop, violas answer, violins run in tutti
    for (b, d, ba, pcs) in pr:
        root = 36 + (ba - 36) % 12; tones = [m for m in range(48, 100) if m % 12 in pcs]; low = [root, None, root, root + (7 if (root + 7) % 12 in pcs else 12), None, root, root + 12, None, root, root + (7 if (root + 7) % 12 in pcs else 12), root, root + 12]; ac = [1, 0, .55, .85, 0, .5, .95, 0, .55, .85, .55, .7]
        brk = K <= b < C
        for q in range(int(d)):
            m = low[q % 12]; t = (b + q) * q8 + P.hum(4); v = dyn(b)
            if m is not None: P.put("ost", strings_note(m, .15, ac[q % 12] * v, r, 6, spread=.3, short=True), max(0, t)); 
            if m is not None and q % 3 == 0: P.put("ostb", strings_note(m - 12 if m > 40 else m, .2, ac[q % 12] * v, r, 3, spread=.15, short=True), max(0, t))
            if b >= A1 and not brk: j = [2, 0, 1, 2, 0, 1, 3, 1, 2, 3, 1, 2][q % 12]; vt = [m for m in tones if m >= 55]; P.put("vla", strings_note(vt[j], .13, (.8 if q % 3 == 0 else .5) * v, r, 5, spread=.4, short=True), max(0, t + .004))
            if (A2 <= b < B or b >= C): j = [0, 1, 2, 3, 2, 1, 2, 3, 4, 3, 2, 1][q % 12]; vt = [m for m in tones if m >= 69]; P.put("run", strings_note(vt[j], .13, (.85 if q % 3 == 0 else .55) * v, r, 6, spread=.65, short=True), max(0, t))
    def brass(tr, text, at, tp, kind, pl, vel, sp=.35, art=.93):
        for (m, t, d, v) in P.notes(text, at, tp, vel): P.put(tr, brass_note(m, d * art, v, r, kind, pl, .035, .13, sp), max(0, t + P.hum(5)))
    brass("theme", G, A1, 0, "horn", 4, .86); brass("theme", G, A2, 0, "horn", 4, .9); brass("bones", G, A2, 0, "trombone", 3, .8); brass("tpt", G, A2, 12, "trumpet", 2, .72, .25)
    brass("theme", G, C, 3, "horn", 4, 1); brass("bones", G, C, 3, "trombone", 3, .95); brass("tpt", G, C, 15, "trumpet", 3, .9, .3); brass("theme", G, F, 0, "horn", 4, 1); brass("bones", G, F, 0, "trombone", 3, .95); brass("tpt", G, F, 12, "trumpet", 3, .95, .3)
    P.put("vmel", solo_string(P.notes(GB, B, 0, .9), T, r, "vln", .1, 16, 7, porta=.04), 0); P.put("vmel", solo_string(P.notes(GB, B, -12, .75), T, r, "vla", -.2, 16, 4, porta=.04), 0)
    brass("theme", "D4:3 F4:6 D4:3 | C4:3 F4:6 C4:3 | D4:3 G4:6 D4:3 | A3:3 D4:6 A3:3 | D4:3 F4:6 D4:3 | E4:3 G4:6 E4:3 | D4:6 E4:6 | C#4:6 E4:2 E4:1 E4:3", B, 0, "horn", 3, .62)
    # low brass pulse + swells
    for (b, d, ba, pcs) in pr:
        v = dyn(b); root = 38 + (ba - 38) % 12
        if K <= b < C or b < A1: P.put("low", brass_note(root, d * q8 * .95, .9 * v, r, "trombone", 4, .08, .2, .3, swell=.75), b * q8)
        elif b >= A2: P.put("low", brass_note(root, min(d, 6) * q8 * .6, .75 * v, r, "tuba", 3, .03, .15, .2, stab=True), b * q8)
    # choir: stabs, then sustained in B and finale
    st = [c for c in pr if A2 <= c[0] < B or c[0] >= C]
    for (b, d, c) in P.voicing(st, 50, 72, 4):
        for (o, v) in ((0, 1), (6, .8)) if d == 12 else ((0, 1),): [P.put("stab", choir_note(m, .34, v * dyn(b), r, "a", 5, .025, .16, .8), (b + o) * q8) for m in c]
    P.pad("choir", [c for c in pr if B <= c[0] < K or c[0] >= C], 53, 77, 4, lambda m, d, v, p: choir_note(m, d, v, r, "a", 6, .16, .35), .85, dyn)
    for q, v in ((0, 1), (3, .7), (5, .6), (6, .9), (9, .8), (12, 1), (15, .7), (17, .6), (18, .9), (21, .7), (23, .7)):
        for b in (K, K + 24): m = 39 if (b - K + q) // 12 == 1 else (36 if (b - K + q) // 12 == 3 else 38); [P.put("chant", choir_note(m + o, .16, v, r, "O", 6, .02, .12, .6, True), (b + q) * q8) for o in (0, 7, 12)]
    # war drums
    d1 = "9.. 5.4 8.3 6.5"; d2 = "9.4 6.5 9.4 7.6"; d3 = "9.. ... 6.. ..."; tk = lambda v: pan(taiko(r, 1.0, 68, v), r.uniform(-.3, .3)); hi = lambda v: pan(drum(r, .5, 118, v, .28, .12, .7, 1, 3000), r.uniform(-.5, .5)); sn = lambda v: pan(snare(r, v), .12)
    for k in range(48):
        b = k * 12; sec = d1 if b < A1 else (d1 if b < A2 else d2 if b < B else d3 if b < K else d2); P.hits("taiko", b, sec, 1, tk, arc=dyn)
        if b >= A2 and not B <= b < K: P.hits("toms", b, "..5 .4. ..5 .46", 1, hi, arc=dyn); P.hits("snare", b, "7.3 4.3 8.3 465", 1, sn, arc=dyn)
        elif b >= A1: P.hits("snare", b, "4.2 3.2 5.2 3.2", 1, sn, arc=dyn)
        if k % 8 == 7: P.hits("toms", b + 6, "567 789", 1, hi)
        if k % 4 == 0 and b not in (I,): P.put("boom", boom(r, dyn(b)), b * q8)
    P.hits("anvil", K, "8.. ... 6.. ..5", 1, lambda v: pan(anvil(r, v), .3), 4); P.hits("anvil", C, "... ... 7.. ...", 1, lambda v: pan(anvil(r, v), .3), 16)
    for s0 in (A1, A2, K, C, F): P.put("cym", pan(cymbal(r, 12 * q8, .9, True), 0), (s0 - 12) * q8); P.put("cym", pan(cymbal(r, 3, .9), r.uniform(-.4, .4)), s0 * q8)
    for q in range(36): P.put("snare", sn(.2 + .75 * q / 36), (C - 12 + q / 3) * q8)
    return P.master(P.mix(dict(ost=(-19.5, -12, lambda x: peak(x, 1800, 3, 1)), ostb=(-22, -16, None), vla=(-23, -10, None), run=(-22, -8, None), theme=(-17, -6, lambda x: peak(x, 1800, 2, 1)), bones=(-19.5, -7, None), tpt=(-19.5, -6, None), vmel=(-17.5, -6, None), low=(-20, -7, None), stab=(-20, -3, None), choir=(-20.5, -3, None), chant=(-18, -4, None),
        taiko=(-16.5, -9, None), toms=(-21, -8, None), snare=(-23, -9, None), boom=(-20, -12, None), anvil=(-24, -6, None), cym=(-24, -6, lambda x: hp(x, 400)))), -13.5, low=-3.5, top=2.0)


def battle2():
    P = Piece("battle_2", 100, 40 * 4); r = P.r; T = P.L + 4; bar = lambda k: (k - 1) * 4; I, R1, M1, K, M2, R2 = bar(1), bar(5), bar(13), bar(21), bar(25), bar(33); s = P.spb
    RIF = "C2:1.5 C2:.5 Db2:1 C2:1 | Eb2:1 Db2:.5 C2:1.5 Bb1:1 | C2:1.5 C2:.5 Db2:1 Eb2:1 | Gb2:1 F2:.5 Eb2:.5 Db2:1 C2:1"
    MEL = "C3:2 G3:2 | Ab3:3 G3:.5 F3:.5 | G3:2 Eb3:1 F3:.5 Eb3:.5 | Db3:3 r:1 | C3:2 G3:1 Bb3:1 | C4:3 Bb3:.5 Ab3:.5 | Ab3:1 F3:1 Db3:1 F3:1 | C3:3.5 r:.5"; CH = "Cm:4 Db:4 Cm:4 Db:4 Cm:4 Ab:4 Db:2 Bbm:2 C5:4"
    dyn = ramp((0, .6), (R1, .8), (M1, .9), (K - .1, .95), (K, .5), (M2 - 1, .85), (M2, 1), (P.beats, 1))
    for (a, e, m, sw) in ((0, M2, 36, [6, 8, 9, 8, 7, 6, 8, 10, 9, 8, 6, 8, 9, 8]), (M2, R2, 37, [6, 9, 12, 10, 8, 6]), (R2, P.beats + 1, 36, [6, 8, 9, 10, 8, 6])): P.put("throat", throat(m, (e - a) * s, 1, r, sw), a * s)   # the drone lifts a semitone with M2
    for b in range(0, 160, 8): up = 1 if M2 <= b < R2 else 0; P.put("drone", strings_note(36 + up, 8 * s, .55 * dyn(b), r, 5, .4, .6, .3), b * s); P.put("drone", strings_note(43 + up, 8 * s, .4 * dyn(b), r, 4, .4, .6, .3), b * s)
    def riff(at, tp, vel, dbl):
        for (m, t, d, v) in P.notes(RIF, at, tp, vel): P.put("lowbr", brass_note(m + 12 * (m + tp < 34), d * .86, v, r, "tuba", 3, .025, .12, .2, stab=True), max(0, t + P.hum(4))); P.put("lowbr2", brass_note(m + 12, d * .82, v, r, "trombone", 3, .022, .12, .35, stab=True), max(0, t + P.hum(4))); P.put("lowstr", strings_note(m + 12, d * .8, v, r, 6, .02, .12, .25), max(0, t))
    for k in (R1, R1 + 16, R2, R2 + 16): riff(k, 0, .9 if k < K else 1, k >= R2)
    prm = P.prog(CH, M1) + P.prog(CH, M2, 1)
    for at, tp, v in ((M1, 0, .85), (M2, 1, 1)):
        for (m, t, d, vv) in P.notes(MEL, at, tp, v): P.put("mel", brass_note(m, d * .96, vv, r, "bone", 3, .05, .2, .3), max(0, t + P.hum(6))); P.put("mel2", brass_note(m - 12, d * .96, vv * .9, r, "trombone", 3, .05, .2, .3), max(0, t + P.hum(6)))
    P.put("vio", solo_string(P.notes(MEL, M2, 13 + 12 - 0, .85), T, r, "vln", .1, 12, 7), 0)   # violins two octaves up over the last statement
    P.pad("trem", prm, 55, 75, 4, lambda m, d, v, p: strings_note(m, d, v, r, 6, .15, .3, .6, trem=True), .75, dyn); P.bass("lowstr", prm, 36, lambda m, d, v: strings_note(m, d, v, r, 6, .05, .3, .25), .8, dyn)
    # chanting warriors in bare fifths; whispering cluster in the break
    def chant(at, bars, pat, v0, up=0):
        for k in range(bars):
            for (o, v, off) in pat: [P.put("chant", choir_note(36 + up + off + i, .26, v * v0, r, "O" if o else "a", 7, .02, .16, .7, True), (at + k * 4 + o) * s + abs(P.hum(8))) for i in (0, 7, 12)]
    cp = [(0, 1, 0), (1.5, .8, 0), (2, .9, 1), (3, .85, 0)]; chant(R1 + 16, 4, cp, .9); chant(R2, 8, cp, 1); chant(I + 8, 2, [(0, .8, 0), (3.5, .6, 1)], .7); chant(M2, 8, [(0, 1, 0), (2.5, .7, 0)], .85, 1)
    for m in (60, 61, 66, 67): P.put("ghost", choir_note(m, 14 * s, .5, r, "u", 5, 3., 2.5, .9, False), (K + .5) * s)
    for k in range(6): d = 2.4; P.put("whis", pan(breath(d, [(0, "u"), (.8, "V@aoe"[k % 5]), (1.6, "i"), (d, "u")], [(0, 0), (1, 1), (d, 0)], r, 1.05, .8), (-1) ** k * .8), (K + k * 2.4) * s)
    tk = lambda v: pan(taiko(r, 1.3, 55, v), r.uniform(-.25, .25)); mid = lambda v: pan(drum(r, .6, 92, v, .32, .14, .65, 1, 2600), r.uniform(-.5, .5)); an = lambda v: pan(anvil(r, v, 620), .28); an2 = lambda v: pan(anvil(r, v, 905), -.4); bn = lambda v: pan(bone_hit(r, r.uniform(.6, 1.1)) * v * .4, r.uniform(-.7, .7))
    for k in range(40):
        b = k * 4; brk = K <= b < M2
        if brk: P.hits("taiko", b, "8..5 .... 7..5 ....", .25, tk); P.hits("bones", b, "..4. 3.5. .3.4 5.3.", .25, bn); continue
        P.hits("taiko", b, "9... ..6. 8... 5.6." if b < M1 else "9..5 ..6. 9..5 6.7.", .25, tk, arc=dyn)
        if b >= R1: P.hits("mid", b, "..5. 6..5 ..5. 6.56" if b < R2 else "6.56 7.56 6.56 7577", .25, mid, arc=dyn); P.hits("anvil", b, ".... 8... .... 8..5", .25, an, arc=dyn)
        elif b >= I + 8: P.hits("anvil", b, ".... 7... .... 7...", .25, an)
        if b >= R2: P.hits("anvil", b, "..4. ..5. ..4. ..5.", .25, an2)
        P.hits("bones", b, "..3. ..4. ..3. .43.", .25, bn)
        if k % 4 == 0: P.put("boom", boom(r, dyn(b)), b * s)
    for q in range(32): P.put("mid", mid(.25 + .7 * q / 32), (M2 - 4 + q / 8) * s)
    for a in (R1, M1, M2, R2): P.put("cym", pan(cymbal(r, 4 * s, .9, True), 0), (a - 4) * s); P.put("cym", pan(cymbal(r, 3, .8), r.uniform(-.4, .4)), a * s)
    P.put("horncall", brass_line([(43, 0, 1.0), (44, 1.0, .4), (43, 1.4, 2.6)], r, "carnyx", 2), (I + 4) * s); P.put("horncall", brass_line([(43, 0, .8), (48, .8, .5), (49, 1.3, 2.4)], r, "carnyx", 2), (K + 8) * s)
    return P.master(P.mix(dict(throat=(-20.5, -10, None), drone=(-24, -10, None), lowbr=(-19, -10, None), lowbr2=(-19, -8, lambda x: peak(x, 1500, 3, 1)), lowstr=(-22, -12, None), mel=(-17.5, -6, None), mel2=(-20.5, -8, None), vio=(-20, -5, None), trem=(-22.5, -6, None), chant=(-18, -4, None), ghost=(-23, 0, None), whis=(-25, 0, None),
        taiko=(-16, -8, None), mid=(-20.5, -9, None), anvil=(-21.5, -5, None), bones=(-28, -6, None), boom=(-19, -12, None), cym=(-25, -6, lambda x: hp(x, 400)), horncall=(-21, 0, None)), hall={125: 3.0, 500: 2.6, 2000: 1.8, 6000: .9, 12000: .5}), -13.5, low=-4, top=3.5)


def victory():
    P = Piece("victory", 100, 16, tail=4.4); r = P.r; s = P.spb; pr = P.prog("D:4 Bb:4 C:4 D:6", 0); m1 = "D4:1 A4:2 G4:.5 F#4:.5 | F4:1 D4:1 F4:1 G4:1 | G4:1.5 E4:.5 G4:1 A4:1 | A4:6"; m2 = "D4:1 F#4:2 E4:.5 D4:.5 | D4:1 Bb3:1 D4:1 F4:1 | E4:1.5 C4:.5 E4:1 G4:1 | F#4:6"; up = ramp((0, .8), (12, 1), (18, 1))
    for (m, t, d, v) in P.notes(m1, 0, 0, .85, arc=up): P.put("horn", brass_note(m, d * .95, v, r, "horn", 4, .04, .5 if d > 3 else .15), t); P.put("tpt", brass_note(m + 12, d * .95, v, r, "trumpet", 3, .035, .5 if d > 3 else .13), t); P.put("vln", strings_note(m + 24, d, v, r, 8, .05, .6 if d > 3 else .2, .6), t)
    for (m, t, d, v) in P.notes(m2, 0, 0, .75, arc=up): P.put("bones", brass_note(m, d * .95, v, r, "trombone", 3, .04, .5 if d > 3 else .15), t); P.put("tpt", brass_note(m + 12, d * .95, v * .8, r, "trumpet", 2, .035, .4 if d > 3 else .13), t)
    P.pad("choir", pr, 54, 78, 4, lambda m, d, v, p: choir_note(m, d, v, r, "a", 6, .12, .7), .9, up); P.pad("str", pr, 50, 74, 4, lambda m, d, v, p: strings_note(m, d, v, r, 6, .1, .7, .5), .8, up); P.bass("bass", pr, 38, lambda m, d, v: brass_note(m, d * .97, v, r, "tuba", 3, .04, .5), .85, up); P.bass("bass", pr, 26, lambda m, d, v: strings_note(m, d, v, r, 5, .06, .6), .8, up)
    for b in (0, 4, 8): P.hits("dr", b, [(0, 1), (1.5, .5), (2, .8), (3, .6), (3.5, .7)], 1, lambda v: taiko(r, 1.2, 68, v), 1, 4)
    for q in range(20): P.put("dr", taiko(r, .7, 72, .3 + .6 * q / 20), (10 + q / 10) * s, .7)
    P.hits("dr", 12, [(0, 1), (.75, .6), (1, .9), (4, 1)], 1, lambda v: taiko(r, 1.6, 62, v), 1, 4)
    for q in range(16): P.put("harp", pluck([62, 66, 69, 74, 78, 81, 86, 90][q % 8], 2, .6, r, "harp", .3), (12 + q * .125) * s)
    P.put("cym", cymbal(r, 4 * s, .9, True), 8 * s); P.put("cym", cymbal(r, 4, 1), 12 * s); P.put("cym", cymbal(r, 3, .7), 0); P.put("boom", boom(r, 1), 12 * s); P.put("boom", boom(r, .7), 0)
    return P.master(P.mix(dict(horn=(-18, -5, None), tpt=(-18, -5, None), vln=(-20, -5, None), bones=(-20, -6, None), choir=(-19, -3, None), str=(-22, -6, None), bass=(-20, -9, None), dr=(-18, -6, None), harp=(-24, -4, None), cym=(-24, -6, lambda x: hp(x, 400)), boom=(-20, -10, None))), -14, False)


def defeat():
    P = Piece("defeat", 70, 14, tail=2.6); r = P.r; s = P.spb; pr = P.prog("Bb:4 Gm:4 A:2 Dm:5", 0); f = ramp((0, .8), (6, .9), (15, .5)); T = P.L + 2.5
    P.put("vc", solo_string(P.notes("D4:1.5 C4:.5 Bb3:1 A3:1 | Bb3:1 G3:2 F3:.5 E3:.5 | E3:1 C#3:1 D3:4.4", 0, 0, .8, arc=f), T, r, "vc", 0, 24), 0); P.pad("str", pr, 50, 67, 3, lambda m, d, v, p: strings_note(m, d, v, r, 7, .35, .9, .5), .55, f); P.bass("low", pr, 36, lambda m, d, v: strings_note(m, d, v, r, 6, .25, .9, .2), .7, f)
    P.pad("choir", pr, 53, 72, 4, lambda m, d, v, p: choir_note(m, d, v, r, "u" if v < .6 else "O", 5, .4, .9), .7, f); P.hits("dr", 0, [(0, .8), (4, .6), (8, .6), (10, .8), (12, .4)], 1, lambda v: lp(taiko(r, 1.8, 52, v), 700), 1, 16)
    P.put("bell", pan(resonate(contact(r, .001), 146.8 * np.array([.5, 1, 1.19, 1.5, 2, 2.5, 3, 4.1, 5.4]), np.array([5, 4, 3, 2.5, 2.2, 1.5, 1.2, .8, .5]), [.6, 1, .7, .4, .7, .3, .25, .2, .1], N(5)), -.2), 10 * s); P.put("bell", pan(resonate(contact(r, .001), 146.8 * np.array([.5, 1, 1.19, 1.5, 2, 2.5, 3, 4.1, 5.4]), np.array([5, 4, 3, 2.5, 2.2, 1.5, 1.2, .8, .5]), [.6, 1, .7, .4, .7, .3, .25, .2, .1], N(5)), -.2), 0, .7)
    return P.master(P.mix(dict(vc=(-17, -5, None), str=(-21, -4, None), low=(-21, -8, None), choir=(-22, -2, None), dr=(-21, -3, None), bell=(-24, -2, None))), -16, False, top=4)


PIECES = dict(music_menu=menu, music_map=mapp, music_battle_1=battle1, music_battle_2=battle2, music_victory=victory, music_defeat=defeat)
