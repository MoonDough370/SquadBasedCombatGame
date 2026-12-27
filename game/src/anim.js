// CPU animation: every soldier has a locomotion layer, an action layer and a flinch layer, solved to one row of the bone palette.
const LOWER = new Float32Array(32), UPPER = new Float32Array(32).fill(1), FULL = new Float32Array(32).fill(1);
for (const b of [0, 1, 16, 17, 18, 19, 20, 21, 22, 23, 30, 31]) { LOWER[b] = 1; UPPER[b] = 0; }
const TB = [1, 24, 25, 26, 27], TBI = new Int8Array(32).fill(-1); TB.forEach((b, i) => TBI[b] = i);
const Q = new Float32Array(128), T = new Float32Array(20), qx = [0, 0, 0, 1];
export const SADDLE = 30, HEAD = 6, CHEST = 4, HAND_R = 15, WPN_R = 24, WPN_L = 25;

function sample(set, c, time, w, mask) {                                    // blend clip c into Q/T; w = 1 with mask null overwrites
  const n = c.n, f = Math.max(0, Math.min(n - 1, time * set.fps * (n - 1) / Math.max(1e-6, c.dur * set.fps))), i = Math.min(n - 1, f | 0), j = Math.min(n - 1, i + 1), a = f - i, A = (c.o + i) * 128, B = (c.o + j) * 128, S = set.Q;
  if (w >= 1 && !mask) {
    for (let k = 0; k < 128; k += 4) { let x = S[A + k] + (S[B + k] - S[A + k]) * a, y = S[A + k + 1] + (S[B + k + 1] - S[A + k + 1]) * a, z = S[A + k + 2] + (S[B + k + 2] - S[A + k + 2]) * a, v = S[A + k + 3] + (S[B + k + 3] - S[A + k + 3]) * a; const l = 1 / Math.sqrt(x * x + y * y + z * z + v * v); Q[k] = x * l; Q[k + 1] = y * l; Q[k + 2] = z * l; Q[k + 3] = v * l; }
  } else for (let b = 0; b < 32; b++) {
    const m = mask ? mask[b] * w : w; if (m <= .001) continue; const k = b * 4;
    let x = S[A + k] + (S[B + k] - S[A + k]) * a, y = S[A + k + 1] + (S[B + k + 1] - S[A + k + 1]) * a, z = S[A + k + 2] + (S[B + k + 2] - S[A + k + 2]) * a, v = S[A + k + 3] + (S[B + k + 3] - S[A + k + 3]) * a;
    const s = x * Q[k] + y * Q[k + 1] + z * Q[k + 2] + v * Q[k + 3] < 0 ? -1 : 1; x = Q[k] + (x * s - Q[k]) * m; y = Q[k + 1] + (y * s - Q[k + 1]) * m; z = Q[k + 2] + (z * s - Q[k + 2]) * m; v = Q[k + 3] + (v * s - Q[k + 3]) * m;
    const l = 1 / Math.sqrt(x * x + y * y + z * z + v * v); Q[k] = x * l; Q[k + 1] = y * l; Q[k + 2] = z * l; Q[k + 3] = v * l;
  }
  const C = (c.o + i) * 20, D = (c.o + j) * 20, X = set.T;
  for (let b = 0; b < 5; b++) { const m = mask ? mask[TB[b]] * w : w; if (m <= .001) continue; for (let k = 0; k < 4; k++) { const e = b * 4 + k, v = X[C + e] + (X[D + e] - X[C + e]) * a; T[e] = k === 3 && b > 0 ? (m > .5 ? v : T[e]) : T[e] + (v - T[e]) * m; } }
}
export class Body {
  constructor(asset, scale = 1) {
    this.as = asset; this.set = asset.clips; this.S = scale; this.px = this.py = this.pz = 0; this.q = [0, 0, 0, 1]; this.wp = new Float32Array(96); this.wq = new Float32Array(128); this.ws = new Float32Array(32).fill(1);
    this.a = null; this.b = null; this.at = 0; this.bt = 0; this.fw = 1; this.fd = .2; this.phase = Math.random(); this.rate = 1; this.speed = 0;
    this.act = null; this.t = 0; this.aw = 0; this.arate = 1; this.limit = 1e9; this.full = 0; this.fin = .1; this.fout = .2; this.lowerW = 1; this.done = false;
    this.hit = null; this.ht = 0; this.hw = 0; this.pitch = 0; this.twist = 0; this.lean = 0; this.dead = null; this.dt = 0; this.hideL = false; this.hideR = false;
  }
  has(n) { return !!this.set.clips[n]; }
  base(n, fade = .22, rate = 1) { this.rate = rate; if (this.b?.name === n) return; const c = this.set.clips[n]; if (!c) return; this.a = this.b; this.at = this.bt; this.b = c; this.bt = c.v ? this.phase * c.dur : (c.loop ? Math.random() * c.dur * (this.a ? 0 : 1) : 0); this.fw = this.a ? 0 : 1; this.fd = fade; }
  play(n, { fade = .1, out = .2, rate = 1, limit = 1e9, full = 0, from = 0 } = {}) { const c = this.set.clips[n]; if (!c) return null; this.act = c; this.t = from; this.arate = rate; this.limit = limit; this.full = full; this.fin = fade; this.fout = out; this.done = false; if (this.aw < .01) this.aw = 0; return c; }
  stop(out) { if (this.act) { this.done = true; if (out !== undefined) this.fout = out; } }
  flinch(n, w = .8) { const c = this.set.clips[n]; if (c) { this.hit = c; this.ht = 0; this.hw = w; } }
  die(n) { this.dead = this.set.clips[n] || null; this.dt = 0; this.dw = 0; }
  tick(dt) {
    const v = this.speed; if (this.b?.v) this.phase = (this.phase + v * dt / (this.b.v * this.b.dur * this.S) + 4) % 1;
    if (this.fw < 1) { this.fw = Math.min(1, this.fw + dt / this.fd); if (this.a) this.at = this.a.v ? this.phase * this.a.dur : (this.at + dt) % this.a.dur; }
    if (this.b) this.bt = this.b.v ? this.phase * this.b.dur : this.b.loop ? (this.bt + dt * this.rate) % this.b.dur : Math.min(this.b.dur, this.bt + dt * this.rate);
    if (this.act) { const c = this.act; if (!this.done) { this.aw = Math.min(1, this.aw + dt / this.fin); this.t = Math.min(this.t + dt * this.arate, this.limit); if (c.loop) this.t %= c.dur; else if (this.t >= c.dur - this.fout * .6) this.done = true; } else { this.t = Math.min(c.dur, this.t + dt * this.arate); this.aw -= dt / this.fout; if (this.aw <= 0) { this.act = null; this.aw = 0; } } }
    if (this.hit) { this.ht += dt; if (this.ht > this.hit.dur) this.hit = null; }
    if (this.dead) { this.dt = Math.min(this.dead.dur, this.dt + dt); this.dw = Math.min(1, this.dw + dt * 9); }
  }
  // write 32 bones x 3 texels (rows of a 3x4 matrix, bind offset removed) into the palette
  solve(out, o) {
    const as = this.as, par = as.par, off = as.off, rest = as.rest, S = this.S, set = this.set, wp = this.wp, wq = this.wq, ws = this.ws, quad = as.quad;
    if (this.a && this.fw < 1) { sample(set, this.a, this.at, 1, null); const w = this.fw; sample(set, this.b, this.bt, w * w * (3 - 2 * w), FULL); } else if (this.b) sample(set, this.b, this.bt, 1, null);
    if (this.act && this.aw > 0) { const w = this.aw * this.aw * (3 - 2 * this.aw); if (this.full || quad) sample(set, this.act, this.t, w, FULL); else { sample(set, this.act, this.t, w, UPPER); if (this.lowerW > .02) sample(set, this.act, this.t, w * this.lowerW, LOWER); } }
    if (this.hit) { const f = this.ht / this.hit.dur, w = this.hw * Math.min(1, this.ht * 14) * Math.min(1, (1 - f) * 3); sample(set, this.hit, this.ht, w, this.lowerW > .5 || quad ? FULL : UPPER); }
    if (this.dead) sample(set, this.dead, this.dt, this.dw, this.dw >= 1 ? null : FULL);
    const R = this.q, pitch = this.dead ? 0 : this.pitch, twist = this.dead ? 0 : this.twist, aim = !quad && (Math.abs(pitch) > .01 || Math.abs(twist) > .01);
    let ax = 0, ay = 0, az = 0, aw = 1; if (aim) { const h = pitch / 6, s = Math.sin(h), c = Math.cos(h), y = twist / 6, sy = Math.sin(y), cy = Math.cos(y); const lx = s * cy, ly = c * sy, lz = -s * sy, lw = c * cy;          // local yaw*pitch
      // conjugate by the root rotation so the aim axis is the soldier's own right hand side
      const x = R[0], yy = R[1], z = R[2], w = R[3], tx = w * lx + x * lw + yy * lz - z * ly, ty = w * ly + yy * lw + z * lx - x * lz, tz = w * lz + z * lw + x * ly - yy * lx, tw = w * lw - x * lx - yy * ly - z * lz; ax = -tw * x + tx * w - ty * z + tz * yy; ay = -tw * yy + ty * w - tz * x + tx * z; az = -tw * z + tz * w - tx * yy + ty * x; aw = tw * w + tx * x + ty * yy + tz * z; }
    const slack = as.head.meta.style === 'bow' && !(this.act && this.aw > .3 && this.act.name.startsWith('bow:') && !this.hit && !this.dead);      // string at rest: it follows the bow, whatever the clip says
    const bolt = as.head.meta.style === 'xbow';
    for (let b = 0; b < 32; b++) {
      const p = par[b], k = b * 4, g = b * 3; let X = Q[k], Y = Q[k + 1], Z = Q[k + 2], W = Q[k + 3], ox, oy, oz, s = S; const ti = quad ? (b === 1 ? 0 : -1) : TBI[b];
      if (ti >= 0) { ox = T[ti * 4]; oy = T[ti * 4 + 1]; oz = T[ti * 4 + 2]; if (ti > 0) s = S * T[ti * 4 + 3]; } else { ox = off[g]; oy = off[g + 1]; oz = off[g + 2]; }
      if (ti === 2 && as.fixL) { ox = off[g]; oy = off[g + 1]; oz = off[g + 2]; }
      let a, c, d, e, bx, by, bz; if (p < 0) { a = R[0]; c = R[1]; d = R[2]; e = R[3]; bx = this.px; by = this.py; bz = this.pz; } else { const h = p * 4; a = wq[h]; c = wq[h + 1]; d = wq[h + 2]; e = wq[h + 3]; bx = wp[p * 3]; by = wp[p * 3 + 1]; bz = wp[p * 3 + 2]; }
      ox *= S; oy *= S; oz *= S; const ux = 2 * (c * oz - d * oy), uy = 2 * (d * ox - a * oz), uz = 2 * (a * oy - c * ox); const x = bx + ox + e * ux + c * uz - d * uy, y = by + oy + e * uy + d * ux - a * uz, z = bz + oz + e * uz + a * uy - c * ux;
      let qX = e * X + a * W + c * Z - d * Y, qY = e * Y + c * W + d * X - a * Z, qZ = e * Z + d * W + a * Y - c * X, qW = e * W - a * X - c * Y - d * Z;
      let xx0 = x, yy0 = y, zz0 = z; if (slack && (b === 26 || b === 27) || bolt && b === 27) { const n = bolt ? 24 : 25, i = n * 4, j = n * 3, A = wq[i], B = wq[i + 1], C = wq[i + 2], D = wq[i + 3], vx = (rest[g] - rest[j]) * S, vy = (rest[g + 1] - rest[j + 1]) * S, vz = (rest[g + 2] - rest[j + 2]) * S, u1 = 2 * (B * vz - C * vy), u2 = 2 * (C * vx - A * vz), u3 = 2 * (A * vy - B * vx); xx0 = wp[j] + vx + D * u1 + B * u3 - C * u2; yy0 = wp[j + 1] + vy + D * u2 + C * u1 - A * u3; zz0 = wp[j + 2] + vz + D * u3 + A * u2 - B * u1; qX = A; qY = B; qZ = C; qW = D; if (!bolt) s = b === 27 ? 0 : S; else if (this.hideR) s = 0; }
      if (aim && b >= 2 && b <= 4) { X = aw * qX + ax * qW + ay * qZ - az * qY; Y = aw * qY + ay * qW + az * qX - ax * qZ; Z = aw * qZ + az * qW + ax * qY - ay * qX; W = aw * qW - ax * qX - ay * qY - az * qZ; qX = X; qY = Y; qZ = Z; qW = W; }
      if ((b === 25 && this.hideL) || (b === 24 && this.hideR)) s = 0; wq[k] = qX; wq[k + 1] = qY; wq[k + 2] = qZ; wq[k + 3] = qW; wp[g] = xx0; wp[g + 1] = yy0; wp[g + 2] = zz0; ws[b] = s;
      if (!out) continue; const x2 = qX + qX, y2 = qY + qY, z2 = qZ + qZ, xx = qX * x2, xy = qX * y2, xz = qX * z2, yy = qY * y2, yz = qY * z2, zz = qZ * z2, wx = qW * x2, wy = qW * y2, wz = qW * z2, jx = rest[g], jy = rest[g + 1], jz = rest[g + 2], q = o + b * 12;
      const m0 = (1 - yy - zz) * s, m1 = (xy - wz) * s, m2 = (xz + wy) * s, m3 = (xy + wz) * s, m4 = (1 - xx - zz) * s, m5 = (yz - wx) * s, m6 = (xz - wy) * s, m7 = (yz + wx) * s, m8 = (1 - xx - yy) * s;
      out[q] = m0; out[q + 1] = m1; out[q + 2] = m2; out[q + 3] = xx0 - m0 * jx - m1 * jy - m2 * jz; out[q + 4] = m3; out[q + 5] = m4; out[q + 6] = m5; out[q + 7] = yy0 - m3 * jx - m4 * jy - m5 * jz; out[q + 8] = m6; out[q + 9] = m7; out[q + 10] = m8; out[q + 11] = zz0 - m6 * jx - m7 * jy - m8 * jz;
    }
  }
  bone(b, l, r = [0, 0, 0]) { const k = b * 4, g = b * 3, a = this.wq[k], c = this.wq[k + 1], d = this.wq[k + 2], e = this.wq[k + 3], s = this.S, ox = l[0] * s, oy = l[1] * s, oz = l[2] * s, ux = 2 * (c * oz - d * oy), uy = 2 * (d * ox - a * oz), uz = 2 * (a * oy - c * ox); r[0] = this.wp[g] + ox + e * ux + c * uz - d * uy; r[1] = this.wp[g + 1] + oy + e * uy + d * ux - a * uz; r[2] = this.wp[g + 2] + oz + e * uz + a * uy - c * ux; return r; }
}
export const quatYaw = (q, y) => { q[0] = 0; q[1] = Math.sin(y / 2); q[2] = 0; q[3] = Math.cos(y / 2); };
