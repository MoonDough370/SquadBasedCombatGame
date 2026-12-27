"""Core DSP toolkit for the Warhost audio build. Everything is synthesised; no samples."""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import zlib, subprocess
import numpy as np
import scipy.signal as ss
from scipy.fft import rfft, irfft, next_fast_len
from numba import njit

SR = 44100
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "game", "assets", "audio")
CACHE = os.environ.get("WARHOST_AUDIO_CACHE", "/tmp/warhost_audio_cache")
os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)


def N(sec): return int(round(sec * SR))
def db(x): return 10.0 ** (x / 20.0)
def rng_for(name): return np.random.default_rng(zlib.crc32(name.encode()))
def tt(n): return np.arange(n) / SR


# ---------------------------------------------------------------- envelopes
def env(pts, n, curve="lin"):
    """Breakpoint envelope [(t, v), ...]; curve 'lin', 'exp' (geometric) or 'cos' (smooth)."""
    t = tt(n); x = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float)
    if curve == "exp":
        return np.exp(np.interp(t, x, np.log(np.maximum(y, 1e-5))))
    if curve == "cos":
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
        u = np.clip((t - x[i]) / np.maximum(x[i + 1] - x[i], 1e-9), 0, 1)
        u = u * u * (3 - 2 * u)
        return y[i] + (y[i + 1] - y[i]) * u
    return np.interp(t, x, y)


def decay(n, t60, attack=0.0005):
    t = tt(n); e = np.exp(-6.908 * t / t60)
    a = max(1, N(attack)); e[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(min(a, n)) / a)[:n]
    return e


def fade(x, a=0.002, b=0.01):
    x = np.array(x, float); na, nb = min(N(a), len(x)), min(N(b), len(x))
    ra = 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / max(na, 1)); rb = 0.5 + 0.5 * np.cos(np.pi * (np.arange(nb) + 1) / max(nb, 1))
    if x.ndim == 2: ra, rb = ra[:, None], rb[:, None]
    if na: x[:na] *= ra
    if nb: x[-nb:] *= rb
    return x


def slow(n, rate, rng, periodic=False):
    """Smooth unit-variance random curve with bandwidth ~rate Hz."""
    if not periodic:   # fast path: smoothed control-rate noise, interpolated
        h = SR / (12.0 * rate); k = int(n / h) + 64; g = np.exp(-0.5 * (np.arange(-14, 15) / 3.0) ** 2); c = np.convolve(rng.normal(size=k), g, "same") / np.sqrt((g ** 2).sum())
        return np.interp(np.arange(n), (np.arange(k) - 24 + rng.random()) * h, c)
    m = n
    f = np.fft.rfftfreq(m, 1 / SR); k = min(len(f), int(6 * rate * m / SR) + 3)
    X = np.zeros(len(f), complex)
    X[1:k] = (rng.normal(size=k - 1) + 1j * rng.normal(size=k - 1)) * np.exp(-0.5 * (f[1:k] / rate) ** 2)
    y = irfft(X, m)[:n]
    return y / (y.std() + 1e-12)


# ---------------------------------------------------------------- noise and filters
_POOL = {}
def shaped_noise(n, pts, rng, periodic=False):
    """Gaussian noise with a spectral envelope given as [(Hz, dB), ...] (log-f interpolation), rms 1.
    With periodic=True the result is circular, so it loops without a seam."""
    if not periodic and n < 400000:   # slice of a cached circular pool
        k = tuple(pts)
        if k not in _POOL: _POOL[k] = shaped_noise(1 << 19, pts, rng_for("pool" + str(k)), True)
        i = int(rng.integers(0, 1 << 19)); y = np.take(_POOL[k], np.arange(i, i + n), mode="wrap"); return y / (y.std() + 1e-12)
    m = n if periodic else next_fast_len(n + 256)
    f = np.maximum(np.fft.rfftfreq(m, 1 / SR), 1.0); pts = list(pts)
    if pts[-1][0] < 16000: pts.append((20000, pts[-1][1] - 11 * np.log2(20000 / pts[-1][0])))   # natural HF roll-off
    if pts[0][0] > 60: pts.insert(0, (25, pts[0][1] - 5 * np.log2(pts[0][0] / 25)))
    g = db(np.interp(np.log(f), np.log([p[0] for p in pts]), [p[1] for p in pts]))
    X = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) * g; X[0] = 0
    y = irfft(X, m)[:n]
    return y / (y.std() + 1e-12)


def lp(x, f, o=2): return ss.sosfilt(ss.butter(o, min(f, SR * .49), "low", fs=SR, output="sos"), x, axis=0)
def hp(x, f, o=2): return ss.sosfilt(ss.butter(o, f, "high", fs=SR, output="sos"), x, axis=0)
def bp(x, a, b, o=2): return ss.sosfilt(ss.butter(o, [a, min(b, SR * .49)], "band", fs=SR, output="sos"), x, axis=0)


def peak(x, f, gain_db, q=1.0):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f / SR; al = np.sin(w) / (2 * q); c = np.cos(w)
    b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    return ss.lfilter(np.array(b) / a[0], np.array(a) / a[0], x, axis=0)


def shelf(x, f, gain_db, high=True):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f / SR; c = np.cos(w); al = np.sin(w) / 2 * np.sqrt(2); r = 2 * np.sqrt(A) * al
    s = -1 if high else 1
    b = [A * ((A + 1) - s * (A - 1) * c + r), s * 2 * A * ((A - 1) - s * (A + 1) * c), A * ((A + 1) - s * (A - 1) * c - r)]
    a = [(A + 1) + s * (A - 1) * c + r, -s * 2 * ((A - 1) + s * (A + 1) * c), (A + 1) + s * (A - 1) * c - r]
    return ss.lfilter(np.array(b) / a[0], np.array(a) / a[0], x, axis=0)


@njit(cache=True, fastmath=True)
def _svf(x, fc, q, mode):
    y = np.empty_like(x); a = 0.0; b = 0.0; g = 0.0; k = 1.0; a1 = 0.0
    for i in range(len(x)):
        if i % 8 == 0:
            g = np.tan(np.pi * min(max(fc[i], 5.0), 20000.0) / 44100.0); k = 1.0 / q[i]; a1 = 1.0 / (1.0 + g * (g + k))
        v3 = x[i] - b; v1 = a1 * a + g * a1 * v3; v2 = b + g * v1
        a = 2 * v1 - a; b = 2 * v2 - b
        y[i] = v2 if mode == 0 else (v1 * k if mode == 1 else x[i] - k * v1 - v2)
    return y


def svf(x, fc, q=0.707, mode="lp"):
    """Time-varying state-variable filter; fc and q may be arrays."""
    n = len(x); fc = np.broadcast_to(np.asarray(fc, float), n).copy(); q = np.broadcast_to(np.asarray(q, float), n).copy()
    return _svf(np.asarray(x, float), fc, q, {"lp": 0, "bp": 1, "hp": 2}[mode])


# ---------------------------------------------------------------- modal synthesis
@njit(cache=True, fastmath=True)
def _res(x, f, t60, g, n):
    y = np.zeros(n)
    for m in range(len(f)):
        r = np.exp(-6.908 / (t60[m] * 44100.0)); w = 2 * np.pi * f[m] / 44100.0
        a1 = 2 * r * np.cos(w); a2 = -r * r; s = g[m] * np.sin(w); y1 = 0.0; y2 = 0.0
        for i in range(n):
            v = a1 * y1 + a2 * y2 + (s * x[i] if i < len(x) else 0.0)
            y2 = y1; y1 = v; y[i] += v
    return y


def resonate(x, f, t60, g, n=None):
    """Bank of damped resonators driven by excitation x (impulse response: g*exp decay*sin)."""
    f, t60, g = (np.atleast_1d(np.asarray(v, float)) for v in (f, t60, g))
    k = f < 20500
    return _res(np.asarray(x, float), f[k], t60[k], g[k], int(n or len(x)))


def bar_modes(f0, count, rng, stretch=1.0, jitter=0.03, split=0.004):
    """Free-free bar flexural modes ((2k+1)^2 law) plus torsional family, with split pairs that beat."""
    k = np.arange(1, count + 1); fl = f0 * ((2 * k + 1) / 3.0) ** (2 * stretch)
    f = np.concatenate([fl, f0 * 3.7 * k[: count // 2]]); f = f * (1 + jitter * rng.normal(size=len(f)))
    return np.concatenate([f, f * (1 + split * rng.normal(size=len(f)))])


def metal(n, f0, rng, count=14, t60=0.8, hf_damp=0.55, bright=0.0, stretch=1.0, exc=None, fmax=15000, split=.004):
    f = bar_modes(f0, count, rng, stretch, split=split); f = f[(f < fmax) & (f > 60)]
    d = t60 * (f / f[0]) ** (-hf_damp) * rng.uniform(.5, 1.5, len(f))
    g = rng.normal(size=len(f)) * (f / 2500.0) ** bright / (1 + (f / 9000.0) ** 3)
    if exc is None: exc = contact(rng, 0.0004)
    return resonate(exc, f, np.maximum(d, .01), g, n)


def contact(rng, width=0.0005, chatter=1, spread=0.02, n=None):
    """Impact excitation: half-sine contact pulse(s) + grit. Wider contact = duller."""
    m = N(spread + width * 4 + .002) if n is None else n; x = np.zeros(m); w = max(2, N(width))
    ts = [0.0] + sorted(rng.uniform(.15, 1, chatter - 1) * spread) if chatter > 1 else [0.0]
    for j, t in enumerate(ts):
        i = N(t); p = np.sin(np.pi * np.arange(w) / w) * (1 + .5 * rng.normal(size=w)); a = 1.0 if j == 0 else rng.uniform(.2, .8)
        e = min(m, i + w); x[i:e] += a * p[: e - i]
    return x


def thud(n, f_hi, f_lo, t_drop, t60, rng=None, drive=1.0):
    """Pitch-dropping body thump."""
    t = tt(n); f = f_lo + (f_hi - f_lo) * np.exp(-t / t_drop); y = np.sin(2 * np.pi * np.cumsum(f) / SR) * decay(n, t60, .0015)
    return np.tanh(drive * y) / np.tanh(drive)


def grains(n, rate_env, rng, f_lo, f_hi, t60=(.002, .012), amp_sigma=.8, q_noise=True):
    """Poisson crackle: short band-limited bursts whose rate (events/s) follows rate_env (array)."""
    y = np.zeros(n + N(.1)); lam = np.asarray(rate_env) / SR; hits = np.nonzero(rng.random(n) < lam)[0]
    for i in hits:
        f = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi))); d = rng.uniform(*t60); m = N(min(d * 1.3, .09)) + 8
        t = tt(m); e = np.exp(-6.9 * t / d) * np.minimum(1, t / .0002)
        s = np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
        if q_noise: s = s * (1 + .8 * rng.normal(size=m))
        y[i:i + m] += np.exp(rng.normal() * amp_sigma) * e * s
    return y[:n]


def add(dst, src, t, g=1.0):
    """Mix src into dst at time t (seconds)."""
    i = N(t); e = min(len(dst), i + len(src))
    if e > i >= 0: dst[i:e] += g * src[: e - i]
    return dst


def add_circ(dst, src, t, g=1.0):
    """Circular mix for loop beds."""
    np.add.at(dst, (N(t) + np.arange(len(src))) % len(dst), g * src) if len(src) > len(dst) else _addc(dst, src, N(t) % len(dst), g)
    return dst


def _addc(dst, src, i, g):
    k = min(len(src), len(dst) - i); dst[i:i + k] += g * src[:k]
    if k < len(src): dst[: len(src) - k] += g * src[k:]


def varispeed(x, ratio):
    m = int(len(x) / ratio); return np.interp(np.arange(m) * ratio, np.arange(len(x)), x)


# ---------------------------------------------------------------- strings / oscillators
@njit(cache=True, fastmath=True)
def _ks(exc, freq, t60, damp, n):
    d = 44100.0 / freq - damp * .5; L = int(d - 0.5); fr = d - L
    ap = (1 - fr) / (1 + fr); buf = np.zeros(L); g = 10 ** (-3.0 / (freq * t60)); y = np.zeros(n); p = 0; z = 0.0; ax = 0.0; ay = 0.0
    for i in range(n):
        s = buf[p]; o = (1 - damp * .5) * s + damp * .5 * z; z = s
        a = ap * o + ax - ap * ay; ax = o; ay = a
        v = (exc[i] if i < len(exc) else 0.0) + g * a
        buf[p] = v; p = p + 1 if p + 1 < L else 0; y[i] = v
    return y


def ks(freq, n, rng, t60=2.0, damp=.5, pick=.18, bright=5000):
    """Karplus-Strong string with pick-position comb and soft pluck."""
    m = int(SR / freq); e = rng.normal(size=m); e -= e.mean(); e = lp(np.concatenate([e, np.zeros(N(.004))]), bright, 1)
    c = max(1, int(pick * m)); e2 = np.concatenate([e, np.zeros(c)]); e2[c:] -= .9 * e
    return _ks(e2, freq, t60, damp, n)


@njit(cache=True, fastmath=True)
def _saw(f, phase):
    y = np.empty(len(f)); p = phase
    for i in range(len(f)):
        dt = f[i] / 44100.0; p += dt
        if p >= 1: p -= 1
        v = 2 * p - 1
        if p < dt: u = p / dt; v -= u + u - u * u - 1
        elif p > 1 - dt: u = (p - 1) / dt; v -= u * u + u + u + 1
        y[i] = v
    return y


def saw(f, rng=None, phase=None): return _saw(np.asarray(f, float), rng.random() if phase is None else phase)


# ---------------------------------------------------------------- space
def conv(x, ir):
    if x.ndim == 1 and ir.ndim == 1: return ss.fftconvolve(x, ir)
    if x.ndim == 1: x = np.stack([x, x], 1)
    return np.stack([ss.fftconvolve(x[:, c], ir[:, c]) for c in (0, 1)], 1)


def make_ir(rt, length, rng, stereo=False, predelay=.0, er=(), hf=None):
    """Diffuse tail from band-split noise with per-band RT60 {Hz: seconds}; er=[(t, gain, lp Hz)]."""
    n = N(length); bands = sorted(rt); chans = []
    for c in range(2 if stereo else 1):
        X = rfft(rng.normal(size=n)); f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1); y = np.zeros(n); t = tt(n)
        lf = np.log2(f)
        for i, b in enumerate(bands):
            w = np.interp(lf, np.log2(bands), np.eye(len(bands))[i])      # triangular partition of unity
            y += irfft(X * w, n) * np.exp(-6.908 * t / rt[b])
        if hf: y = lp(y, hf, 1)
        y *= np.minimum(1, t / .012); y /= np.sqrt((y ** 2).sum())
        out = np.zeros(n + N(predelay)); out[N(predelay):] = y
        for (te, ge, fe) in er:
            te2 = te * (1 + (.13 * rng.uniform(-1, 1) if stereo else 0)); d = np.zeros(N(.004)); d[0] = 1
            add(out, lp(d, fe, 1), te2, ge * (rng.choice([-1, 1]) if stereo else 1))
        chans.append(out)
    return np.stack(chans, 1) if stereo else chans[0]


_IR = {}
def outdoor(x, amount=.35, big=False, tail=None):
    """Open-field space: ground bounce, a few scattered slaps, faint dull diffuse tail."""
    k = "big" if big else "small"
    if k not in _IR:
        r = rng_for("outdoor" + k); er = [(.0031, .32, 5000), (.0117, .20, 4200), (.023, .14, 3600), (.041, .12, 3000), (.067, .08, 2400), (.093, .06, 2000)]
        if big: er += [(.17, .10, 1500), (.29, .08, 1200), (.46, .05, 900)]
        _IR[k] = make_ir({125: 1.1, 500: .9, 2000: .55, 6000: .25} if not big else {80: 2.6, 400: 2.2, 1500: 1.4, 5000: .5}, 1.0 if not big else 2.8, r, er=er, predelay=.02)
        d = _IR[k].copy(); d[: N(.02)] = 0; _IR[k] += hp(d, 180 if not big else 110, 2) * (.40 if not big else .9) - d
    w = conv(x, _IR[k]); n = len(w) if tail is None else min(len(w), len(x) + N(tail))
    y = amount * w[:n]; y[: len(x)] += x[: n]
    return y


# ---------------------------------------------------------------- dynamics and metering
def sat(x, drive=1.5): return np.tanh(x * drive) / np.tanh(drive)


def limiter(x, ceil=.89, look=.004, rel=.08):
    a = np.abs(x) if x.ndim == 1 else np.abs(x).max(1); from scipy.ndimage import maximum_filter1d, uniform_filter1d
    w = N(look); need = np.minimum(1, ceil / np.maximum(maximum_filter1d(a, 2 * w + 1), 1e-9)); g = _rel(need, np.exp(-1 / (rel * SR)))
    g = np.minimum(uniform_filter1d(g, w), 1.0)
    y = x * (g if x.ndim == 1 else g[:, None]); return np.clip(y, -ceil, ceil)


@njit(cache=True)
def _rel(need, k):
    g = np.empty_like(need); s = 1.0
    for i in range(len(need)):
        s = need[i] if need[i] < s else need[i] + (s - need[i]) * k
        g[i] = s
    return g


def compress(x, thr_db=-18, ratio=2.0, att=.02, rel=.25, makeup=0):
    a = x if x.ndim == 1 else x.mean(1); e = np.sqrt(_foll(a * a, np.exp(-1 / (att * SR)), np.exp(-1 / (rel * SR))) + 1e-12)
    g = db(np.minimum(0, (thr_db - 20 * np.log10(e)) * (1 - 1 / ratio)) + makeup)
    return x * (g if x.ndim == 1 else g[:, None])


@njit(cache=True)
def _foll(x, ka, kr):
    y = np.empty_like(x); s = 0.0
    for i in range(len(x)):
        k = ka if x[i] > s else kr
        s = x[i] + (s - x[i]) * k; y[i] = s
    return y


def kweight(x):
    b1, a1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]
    b2, a2 = [1, -2, 1], [1, -1.99004745483398, .99007225036621]
    return ss.lfilter(b2, a2, ss.lfilter(b1, a1, x, axis=0), axis=0)


def lufs(x, win=.4, hop=.1):
    """(integrated gated, max momentary) BS.1770 style (48k coefficients, fine at 44.1k for our use)."""
    x = x[:, None] if x.ndim == 1 else x; k = kweight(np.concatenate([x, np.zeros((N(win), x.shape[1]))])) ** 2
    c = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(k, 0)]); w, h = N(win), N(hop); i = np.arange(0, len(k) - w + 1, h)
    p = ((c[i + w] - c[i]) / w).sum(1) + 1e-12; L = -0.691 + 10 * np.log10(p)
    g = L > -70
    if not g.any(): return -99., -99.
    th = -0.691 + 10 * np.log10(p[g].mean()) - 10; g2 = g & (L > th)
    return float(-0.691 + 10 * np.log10(p[g2].mean())), float(L.max())


def finish(x, peak_db=-1.5, target=None, lo=42, fout=.03, trim=True, fin=.001):
    """SFX delivery: remove sub/DC, trim dead air, bring max short-term loudness (100 ms window) to target, limit, fade."""
    x = hp(np.asarray(x, float), lo, 2)
    if trim:
        a = np.abs(x); m = a.max(); k = np.nonzero(a > m * 10 ** (-56 / 20))[0]; x = x[max(0, k[0] - 20): k[-1] + 1]
        # cut the tail where it stays 50 dB under the loudest part
        e = np.sqrt(np.convolve(x ** 2, np.ones(441) / 441, "same")); k = np.nonzero(e > e.max() * 10 ** (-46 / 20))[0]; x = x[: min(len(x), k[-1] + N(.03))]
    x = x / np.abs(x).max()
    if target is not None:
        g = db(target - lufs(x, .1, .02)[1]); c = db(peak_db)
        if g > c:   # soft-clip up to ~6 dB of transient, then limit: keeps impacts punchy
            k = min(g / c, 2.0); x = c * np.tanh(k * x * 1.15) / np.tanh(k * 1.15); g = db(target - lufs(x, .1, .02)[1]); x = limiter(x * g, c, .002, .05) if g > 1 else x * g
        else: x = x * g
    else: x = x * db(peak_db)
    return fade(x, fin, min(fout, len(x) / SR * .4))


# ---------------------------------------------------------------- files
def ffmpeg():
    import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()


def encode(x, path, args=("-b:a", "96k"), lowpass=None):
    ch = 1 if x.ndim == 1 else 2; x = np.asarray(x, np.float32); rng = np.random.default_rng(0)
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", str(ch), "-i", "-", "-c:a", "libmp3lame", "-compression_level", "0", *args]
    if lowpass: cmd += ["-cutoff", str(lowpass)]
    subprocess.run(cmd + ["-map_metadata", "-1", path], input=x.tobytes(), check=True)


def decode(path, ch=1):
    r = subprocess.run([ffmpeg(), "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", str(ch), "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(r, np.float32).astype(float); return x if ch == 1 else x.reshape(-1, ch)
