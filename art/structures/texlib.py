"""Tiling noise / height-field helpers shared by every texture generator (pure numpy + scipy + cv2)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
cv2.setNumThreads(2)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tex_cache')


def rng(seed): return np.random.default_rng(seed)


def fnoise(h, w, lo_x, lo_y=None, beta=2.0, seed=0, norm=True):
    """Periodic coloured noise. lo_x / lo_y = largest feature size in px along x / y (anisotropy)."""
    lo_y = lo_y or lo_x
    r = rng(seed)
    f = np.fft.rfft2(r.standard_normal((h, w)))
    fy = np.fft.fftfreq(h)[:, None] * lo_y
    fx = np.fft.rfftfreq(w)[None, :] * lo_x
    k = np.sqrt(fx * fx + fy * fy)
    amp = 1.0 / np.maximum(1.0, k) ** beta
    amp[0, 0] = 0
    n = np.fft.irfft2(f * amp, s=(h, w))
    if norm:
        n = (n - n.mean()) / (n.std() + 1e-9)
    return n


def n01(n, k=0.5): return np.clip(0.5 + n * k * 0.5, 0, 1)
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-12), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if np.ndim(t) == 2: t = t[..., None]
    return a * (1 - t) + b * t
def blur(x, s, wrap=True): return ndi.gaussian_filter(x, s, mode='wrap' if wrap else 'nearest')


def remap(img, dx, dy):
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return ndi.map_coordinates(img, [(y + dy) % h, (x + dx) % w], order=1, mode='grid-wrap')


def normal_from_height(hgt, strength=1.0, wrap_y=True):
    """hgt in px units -> OpenGL (+Y) tangent normal."""
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5
    if wrap_y:
        gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5
    else:
        gy = np.gradient(hgt, axis=0)
    n = np.stack([-gx * strength, gy * strength, np.ones_like(hgt)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def cavity(hgt, s=(3, 10), k=0.09):
    a = np.ones_like(hgt)
    for q in s:
        a *= np.clip(1 - np.maximum(0, blur(hgt, q) - hgt) * k * 6 / q, 0.25, 1)
    return a


def voronoi(h, w, pts, k=2, sx=1.0, sy=1.0):
    """Periodic voronoi; pts Nx2 (x,y) in px. Returns dists (k) and ids."""
    t = cKDTree(np.c_[pts[:, 0] * sx, pts[:, 1] * sy] % [w * sx, h * sy], boxsize=[w * sx, h * sy])
    y, x = np.mgrid[0:h, 0:w]
    return t, x * sx, y * sy


def poisson(h, w, r, seed, sx=1.0, sy=1.0, tries=4000):
    """Periodic dart throwing for even stones."""
    g = rng(seed); pts = []
    W, H = w * sx, h * sy
    cand = g.random((tries, 2)) * [W, H]
    for c in cand:
        ok = True
        if pts:
            d = np.abs(np.array(pts) - c); d = np.minimum(d, [W, H] - d)
            ok = (np.hypot(d[:, 0], d[:, 1]) > r).all()
        if ok: pts.append(c)
    return np.array(pts) / [sx, sy]


def save(name, base, hgt, rough, metal, nstr=1.0, ao=None, wrap_y=True, orm_size=512):
    os.makedirs(OUT, exist_ok=True)
    base = np.clip(base, 0, 1)
    nm = normal_from_height(hgt, nstr, wrap_y) * 0.5 + 0.5
    if ao is None: ao = cavity(hgt)
    orm = np.stack([ao, np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], -1)
    def wr(sfx, im):
        cv2.imwrite(f'{OUT}/{name}_{sfx}.png', (np.clip(im, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
    wr('base', base); wr('normal', nm)
    if orm_size != orm.shape[0]:
        orm = cv2.resize(orm.astype(np.float32), (orm_size * orm.shape[1] // orm.shape[0], orm_size), interpolation=cv2.INTER_AREA)
    wr('orm', orm)
