// Builds a battle from two army lists.
import { UNITS, FACTIONS, FORMATIONS, BIOMES } from './data.js';
import { Battle } from './battle.js';
import { Commander, arrange, isRanged } from './ai.js';
import { siegeSetup } from './siege.js';
import * as A from './assets.js';
export function armyFor(fac, size, rnd = Math.random, tierBias = 0) {        // a sensible random army of about `size` line-troop equivalents
  const T = FACTIONS[fac].troops, W = { line: 3, spear: 1.6, shock: 2, arch: 2.4, mage: .8, cav: 2.2, monster: 1.4 }, out = []; let tot = 0; const w = T.map(id => { const d = UNITS[id], v = W[d.cls] * (.75 + rnd() * .5) * (1 + (d.tier - 2.5) * tierBias); tot += v; return v; }); const gold = size * 58; T.forEach((id, i) => { const d = UNITS[id], n = Math.round(gold * w[i] / tot / d.cost), lo = d.cls === 'monster' || d.cls === 'mage' ? 1 : 3; if (n >= lo) out.push({ id, n: Math.min(d.cls === 'monster' ? 5 : 999, n) }); }); return out;
}
const MAXSQ = 36;
export function splitSquads(list, max = MAXSQ) { const o = []; for (const { id, n } of list) { let r = n; const k = Math.ceil(n / max); for (let i = 0; i < k; i++) { const c = Math.ceil(r / (k - i)); o.push({ id, n: c }); r -= c; } } return o; }
export function trim(list, cap) { const tot = list.reduce((s, x) => s + x.n * (UNITS[x.id].cls === 'monster' ? 3 : 1), 0), f = cap / tot > .88 ? 1 : cap / tot; return list.map(x => { const n = Math.max(1, Math.round(x.n * f)); return { id: x.id, n, res: Math.max(0, x.n - n) }; }); }
export async function preload(cfg) { const ids = new Set(); for (const s of cfg.sides) { ids.add(s.hero); for (const q of s.squads) ids.add(q.id); const F = UNITS[s.hero].fac; if (F === 'hollow') ids.add('sk_sword'); } for (const id of [...ids]) { const d = UNITS[id]; if (d.mount) ids.add(d.mount); if (d.ride) ids.add(d.ride); } const assets = {}; await Promise.all([...ids].map(async id => { assets[id] = await A.unit(id); })); return assets; }
export function build(cfg, world, assets, cap) {
  const B = new Battle({ world, assets, diff: cfg.diff, playerTeam: 0, seed: cfg.seed }); B.cfg = cfg; if (cfg.kind === 'siege') return siegeSetup(B, cfg, cap);
  const wt = cfg.sides.map(s => s.squads.reduce((a, q) => a + q.n * (UNITS[q.id].cls === 'monster' ? 3 : 1), 0)), sh0 = Math.max(.3, Math.min(.7, wt[0] / (wt[0] + wt[1] || 1))), caps = wt[0] + wt[1] <= cap * 1.1 ? [1e4, 1e4] : [cap * sh0, cap * (1 - sh0)];
  for (let t = 0; t < 2; t++) { const S = cfg.sides[t], sgn = t ? -1 : 1, face = t ? 0 : Math.PI, z0 = -(-sgn) * 88, L = trim(splitSquads(S.squads), caps[t]); const qs = L.map(({ id, n, res }) => B.addSquad(t, id, n, 0, z0, face, { reserve: res })); arrange(qs); const s = Math.sin(face), c = Math.cos(face); for (const q of qs) { q.x = c * q.fol[0] + s * q.fol[1]; q.z = z0 - s * q.fol[0] + c * q.fol[1]; q.x = Math.max(-140, Math.min(140, q.x)); q.layout(); for (const m of q.men) { const l = q.lay[m.slot], X = q.x + s * l[1] + c * l[0], Z = q.z + c * l[1] - s * l[0], P = { x: X, z: Z }; world.collide(P, m.mount ? .7 : .4, world.h(X, Z)); m.x = P.x; m.z = P.z; m.y = world.h(P.x, P.z); m.yaw = m.face = face; if (m.mount) { m.mount.x = m.x; m.mount.z = m.z; m.mount.y = m.y; m.mount.yaw = face; } } q.cx = q.x; q.cz = q.z; if (t && B.diffId === 'hard') q.mor += 8; }
    const hz = z0 + (t ? 1 : -1) * 6; const h = B.hero(S.hero, t, 2, hz, face, S.ride !== false, t === 0 && cfg.play !== false); if (UNITS[S.hero].cls !== 'hero') h.hero = true; B.commanders.push(new Commander(B, t, { style: S.style, all: t === 0 && cfg.play === false })); }
  B.edge = [1, -1]; if (cfg.play === false) { B.player = null; } return B;
}
