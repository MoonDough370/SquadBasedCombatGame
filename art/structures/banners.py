"""War standard: pole + separate cloth node."""
import sys
from siege import *
GOLD = (1.0, .74, .30)


def pole(name, L):
    m = Model(name, 71, grime=(.35, .35), ground=False, ao=(.35, .35)); n = 8 if not L else 5; zc = 3.02
    m.tube([(0, 0, .16), (0, 0, 1.6), (0, 0, 3.12)], [.024, .023, .020], n, 'log', caps=''); m.tube([(0, 0, 0), (0, 0, .10), (0, 0, .2), (0, 0, .21)], [0, .022, .030, .025], n, 'plate', caps='')
    m.tube([(0, 0, .92), (0, 0, 1.38)], .0285, n, 'leather', caps='', wrap=2, usc=3)
    for z in (.9, 1.4, 2.86) if not L else (): m.tube([(0, 0, z - .018), (0, 0, z), (0, 0, z + .018)], [.028, .036, .028], n, 'plate', caps='', tint=GOLD)
    y = -.035; m.tube([(-.56, y, zc), (.56, y, zc)], .020, n, 'log', caps='')
    for s in (-1, 1): m.tube([(s * .53, y, zc), (s * .57, y, zc), (s * .60, y, zc), (s * .64, y, zc), (s * .70, y, zc)] if not L else [(s * .55, y, zc), (s * .60, y, zc), (s * .70, y, zc)], [.024, .034, .022, .034, 0] if not L else [.026, .034, 0], 7 if not L else 4, 'plate', caps='', tint=GOLD)
    if not L:
        m.tube([(-.055, y - .012, zc - .05), (.055, y + .03, zc + .05)], .012, 5, 'rope', caps=''); m.tube([(.055, y - .012, zc - .05), (-.055, y + .03, zc + .05)], .012, 5, 'rope', caps=''); m.tube([(0, 0, zc - .06), (0, 0, zc + .06)], .034, 8, 'rope', caps='', wrap=3)
        for s in (-1, 1):   # side cords with tassels
            m.tube([(s * .55, y, zc), (s * .36, .0, zc + .10), (0, .01, zc + .15)], .007, 4, 'rope', caps=''); m.tube([(s * .575, y, zc - .01), (s * .58, y - .005, zc - .16)], .006, 3, 'rope', caps=''); m.tube([(s * .58, y - .005, zc - .15), (s * .58, y - .005, zc - .18), (s * .58, y - .005, zc - .21), (s * .58, y - .005, zc - .36)], [.010, .024, .017, .026], 6, 'rope', caps='b', end='rope', tint=(1., .72, .32), usc=.2)
    # leaf-blade finial
    m.tube([(0, 0, 3.08), (0, 0, 3.12), (0, 0, 3.15), (0, 0, 3.18)], [.022, .038, .038, .018], n, 'plate', caps='', tint=GOLD); m.tube([(0, 0, 3.17), (0, 0, 3.225), (0, 0, 3.27), (0, 0, 3.40)] if not L else [(0, 0, 3.17), (0, 0, 3.24), (0, 0, 3.40)], [.013, .050, .046, 0] if not L else [.013, .05, 0], 4, 'plate', caps='', squash=(1, .28), angle=20, tint=(1.3, 1.28, 1.2))
    # cloth: 1.0 x 2.0 m, UV 0-1, vertex R = flutter weight
    c = m.child('banner_cloth', (0, y, zc)); c.cloth_raw = True; nu, nv = (8, 14) if not L else (4, 6); P = np.zeros((nv + 1, nu + 1, 3)); UV = np.zeros((nv + 1, nu + 1, 2)); T = np.ones((nv + 1, nu + 1, 3))
    for j in range(nv + 1):
        for i in range(nu + 1): u, v = i / nu, j / nv; P[j, i] = (-.5 + u, y - .024 + .022 * min(1, v * 8) * 0 - .030 * math.sin(u * 11 + .6) * v ** .5 - .03 * math.sin(v * 5) * v - .075 * v, zc + .022 - 2.0 * v); UV[j, i] = (u, v); T[j, i, 0] = 0 if v < .02 else v ** 1.15
    c.grid(P[::-1], 'banner_cloth', UV[::-1], tint=T[::-1].reshape(-1, 3), angle=180); return m


ITEMS = dict(banner_pole=(pole, C(group='banner', pivot='butt of the pole on the ground; hand grip centre y=1.15', grip_y=1.15, cloth=C(material='banner_cloth', size=[1.0, 2.0], uv='0-1, v=0 at the crossbar', flutter='COLOR_0.r: 0 at the crossbar -> 1 at the hem (set material.vertexColors=false when shading)', alpha='maps carry the cut outline in alpha: use alphaTest 0.5, side: DoubleSide'),
                                  textures={f: C(banner=f'banner_{f}.webp', emblem=f'emblem_{f}.webp') for f in ('ashkeep', 'halftusk', 'sylvan', 'khazdur', 'hollow', 'horned', 'free')}, collision=C(type='none'))))
TEXSET = dict(trim=dict(base=512, normal=512, orm=256), banner_cloth=dict(basefile=f'{TEX}/banner_ashkeep.png', alpha=True, normal=0, orm=0, q=74, double=True, clamp=True))
if __name__ == '__main__': build('banners', ITEMS, TEXSET, sys.argv[1:] or None)
