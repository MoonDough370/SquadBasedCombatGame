// Commanders: decide what whole squads do. Used by the enemy, by allied squads you delegate, and for both sides of a siege.
import { UNITS } from './data.js';
import { wrap, angTo } from './battle.js';
import { PLAY } from './world.js';
const { sin, cos, hypot, atan2, max, min, random, PI, abs } = Math, clamp = (x, a, b) => x < a ? a : x > b ? b : x;
export const isRanged = q => q.cls === 'arch' || q.cls === 'mage';
// give several squads places beside and behind each other; [left, forward] from the leader
export function arrange(list, frontGap = 0) {
  const F = list.filter(q => !isRanged(q) && q.cls !== 'cav'), A = list.filter(isRanged), C = list.filter(q => q.cls === 'cav'); const W = q => { q.layout(); return max(4, (q.width || Math.sqrt(q.n) * 2)); }; const row = (L, z) => { const w = L.map(W), tot = w.reduce((a, b) => a + b + 2, -2); let x = tot / 2; L.forEach((q, i) => { q.fol = [x - w[i] / 2, z - (z ? 0 : q.depth || 0)]; x -= w[i] + 2; }); return tot; };
  const fw = max(row(F, frontGap), row(A, frontGap - (F.length ? 10 : 0)), 6); C.forEach((q, i) => { const w = W(q); q.fol = [(i % 2 ? -1 : 1) * (fw / 2 + w / 2 + 6 + (i >> 1) * (w + 4)), frontGap - 2]; }); return list;
}
export function placeAt(B, list, x, z, face) { if (list.length === 1) { list[0].fol = [0, 0]; } else arrange(list); const s = sin(face), c = cos(face); for (const q of list) B.order(q, 'move', x + c * q.fol[0] + s * q.fol[1], z - s * q.fol[0] + c * q.fol[1], face); }
export class Commander {
  constructor(B, team, o = {}) { this.B = B; this.team = team; this.t = random(); this.o = o; this.pic = new Map(); this.phase = 'form'; this.wait = o.wait ?? 4 + random() * 5; this.style = o.style || (random() < .72 ? 'attack' : 'stand'); }
  mine() { return this.B.squads.filter(q => q.team === this.team && q.men.length && !q.rout && (this.team !== this.B.playerTeam || q.deleg || this.o.all)); }
  update(dt) {
    const B = this.B; if (B.over) return; const h = B.heroes[this.team]; if (h?.alive && h !== B.player && !h.scripted) this.heroPlan(h, dt); if ((this.t -= dt) > 0) return; this.t = 1.1 + random() * .7; const L = this.mine(); if (!L.length) return; if (this.o.siege) return this.o.siege(this, L);
    const E = B.squads.filter(q => q.team !== this.team && q.men.length && !q.rout); const eh = B.heroes[1 - this.team]; if (!E.length) { for (const q of L) if (q.order !== 'charge') B.order(q, 'charge'); return; }
    let ex = 0, ez = 0, en = 0; for (const q of E) { ex += q.cx * q.n; ez += q.cz * q.n; en += q.n; } ex /= en; ez /= en; const main = L.filter(q => q.cls !== 'cav'); const M = main.length ? main : L; let mx = 0, mz = 0, mn = 0; for (const q of M) { mx += q.cx * q.n; mz += q.cz * q.n; mn += q.n; } mx /= mn; mz /= mn; const D = hypot(ex - mx, ez - mz), a = atan2(ex - mx, ez - mz);
    let near = 1e9; for (const q of M) for (const e of E) near = min(near, hypot(q.cx - e.cx, q.cz - e.cz)); const myR = L.filter(isRanged).reduce((s, q) => s + q.n, 0), enR = E.filter(isRanged).reduce((s, q) => s + q.n, 0);
    if (this.phase === 'form') { if (B.time > this.wait || near < 60) { this.phase = this.style === 'stand' && myR > enR * 1.15 ? 'stand' : 'go'; this.t0 = B.time; this.hx = mx; this.hz = mz; } else return; }
    if (this.phase === 'stand' && (B.time - this.t0 > 60 || near < 24 || myR < enR)) this.phase = 'go'; const clash = near < 26;
    for (const q of L) { const p = this.pic.get(q) || {}; this.pic.set(q, p); const ne = B.nearSquad(q), nd = ne ? hypot(ne.cx - q.cx, ne.cz - q.cz) : 1e9;
      if (q.cls === 'cav') { this.cav(q, p, E, ex, ez, a, clash, nd); continue; }
      if (isRanged(q)) { if (this.phase === 'stand') { if (q.order !== 'hold') B.order(q, 'hold'); continue; } if (q.men[0].ammo <= 0) { if (q.order !== 'charge') B.order(q, 'charge'); continue; } if (nd < 17 && !isRanged(ne) && q.d.spd > 4.7 && !(p.fb > B.time)) { p.fb = B.time + 9; B.order(q, 'back'); } else if (!(p.fb > B.time) && q.order !== 'advance') B.order(q, 'advance'); if (q.form !== 'loose') B.setForm(q, 'loose'); continue; }
      if (this.phase === 'stand') { if (q.order !== 'hold') { B.order(q, 'hold'); } if (q.d.shield && q.form !== 'shield' && enR > 5) B.setForm(q, 'shield'); if (nd < 11) B.order(q, 'charge'); continue; }
      const shock = q.cls === 'shock' || q.cls === 'monster' || q.d.fury; if (nd < (shock ? 24 : q.d.tier < 2 ? 14 : 12)) { if (q.order !== 'charge') { if (q.form === 'shield') B.setForm(q, 'line'); B.order(q, 'charge'); B.ev('warcry', q); } } else if (q.order !== 'advance' && !(q.order === 'charge' && nd < 34)) B.order(q, 'advance'); }
  }
  cav(q, p, E, ex, ez, a, clash, nd) { const B = this.B; if (q.order === 'charge') { if (nd > 50 && B.time - p.ch > 14 && !clash) { p.fl = 0; B.order(q, 'hold'); } else { if (!p.re || p.re < B.time) { p.re = B.time + 8; const soft = E.filter(isRanged).sort((m, n) => hypot(m.cx - q.cx, m.cz - q.cz) - hypot(n.cx - q.cx, n.cz - q.cz))[0]; if (soft && random() < .7) { q.tgtSq = soft; } } return; } } if (nd < 26 || (p.fl && (clash || !q.moving)) || B.time > this.wait + 45) { p.ch = B.time; B.order(q, 'charge'); const soft = E.filter(isRanged)[0]; if (soft && random() < .75) q.tgtSq = soft; B.ev('warcry', q); return; } if (!p.fl) { p.fl = (q.idx & 1 ? 1 : -1); const l = a + p.fl * PI / 2, k = 62; B.order(q, 'move', clamp(ex + sin(l) * k - sin(a) * 14, -150, 150), clamp(ez + cos(l) * k - cos(a) * 14, -150, 150)); B.setForm(q, 'wedge'); } }
  heroPlan(h, dt) { const B = this.B; const L = B.squads.filter(q => q.team === this.team && q.men.length && !q.rout && !isRanged(q)); const e = B.nearest(h, 26); const eng = L.some(q => q.eng > .15); h.hold = !(eng || !L.length || (e && hypot(e.x - h.x, e.z - h.z) < 12)); if (h.hold && L.length) { const q = L.reduce((a, b) => a.n > b.n ? a : b); h.post = [q.cx - sin(q.face) * ((q.depth || 2) + 4), q.cz - cos(q.face) * ((q.depth || 2) + 4), q.face]; } else h.post = null; if (eng && (h.abil || 0) < B.time && random() < dt * .25) B.ability(h); }
}
