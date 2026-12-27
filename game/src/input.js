// Keyboard + mouse, every standard gamepad (with rumble) and touch, mapped onto one set of actions.
const KEYS = { KeyW: 'up', KeyS: 'down', KeyA: 'left', KeyD: 'right', ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right', Space: 'jump', ShiftLeft: 'sprint', KeyE: 'kick', KeyF: 'use', KeyX: 'swap', KeyC: 'ability', KeyV: 'ability2', KeyQ: 'orders', Tab: 'forms', KeyM: 'tactical', KeyT: 'lock', KeyZ: 'delegate', Escape: 'pause', Enter: 'accept', Backspace: 'cancel', Digit0: 'sq0', Digit1: 'sq1', Digit2: 'sq2', Digit3: 'sq3', Digit4: 'sq4', Digit5: 'sq5', Digit6: 'sq6', Digit7: 'sq7', Digit8: 'sq8', BracketLeft: 'prev', BracketRight: 'next', KeyR: 'rotR', KeyG: 'rotL', KeyH: 'help' };
// standard mapping: 0 A 1 B 2 X 3 Y 4 LB 5 RB 6 LT 7 RT 8 back 9 start 10 L3 11 R3 12-15 dpad 16 home
const PAD = { 0: ['jump', 'accept'], 1: ['kick', 'cancel'], 2: ['use', 'alt'], 3: ['swap', 'alt2'], 4: ['orders', 'tabL'], 5: ['ability', 'forms2', 'tabR'], 6: ['block'], 7: ['attack'], 8: ['tactical'], 9: ['pause'], 10: ['sprint'], 11: ['lock'], 12: ['dup'], 13: ['ddown'], 14: ['dleft', 'prev'], 15: ['dright', 'next'] };
export const input = {
  device: 'kbm', padType: 'xbox', padName: '', mx: 0, my: 0, lx: 0, ly: 0, sx: 0, sy: 0, wheel: 0, px: innerWidth / 2, py: innerHeight / 2, held: {}, pressed: {}, released: {}, time: {}, sens: 1, padSens: 1, invert: false, rumbleOn: true, locked: false, wantLock: false, touch: null, onDevice: null,
};
const raw = { keys: {}, mouse: {}, pad: {}, touch: {}, dx: 0, dy: 0, wheel: 0 }, prev = {};
const setDev = d => { if (input.device !== d) { input.device = d; document.documentElement.dataset.device = d; input.onDevice?.(d); } };
const typing = e => /INPUT|TEXTAREA|SELECT/.test(e.target?.tagName || '');
addEventListener('keydown', e => { if (typing(e)) return; const a = KEYS[e.code]; if (a) { raw.keys[a] = 1; if (!e.repeat) setDev('kbm'); if (e.code === 'Tab' || e.code === 'Space' || e.code.startsWith('Arrow') || e.code === 'Backspace') e.preventDefault(); } });
addEventListener('keyup', e => { const a = KEYS[e.code]; if (a) raw.keys[a] = 0; });
addEventListener('blur', () => { raw.keys = {}; raw.mouse = {}; });
addEventListener('mousemove', e => { if (input.device === 'touch') return; input.px = e.clientX; input.py = e.clientY; if (input.locked || raw.mouse.drag) { raw.dx += e.movementX; raw.dy += e.movementY; } if (Math.abs(e.movementX) + Math.abs(e.movementY) > 3) setDev('kbm'); });
const canvasHit = e => e.target?.id === 'view' || e.target?.closest?.('.pass');
addEventListener('mousedown', e => { if (!canvasHit(e) || input.device === 'touch') return; raw.mouse[['attack', 'lock', 'block'][e.button]] = 1; setDev('kbm'); if (input.wantLock && !input.locked) { raw.mouse.drag = 1; try { const p = document.getElementById('view').requestPointerLock?.(); p?.catch?.(() => {}); } catch {} } });
addEventListener('mouseup', e => { raw.mouse[['attack', 'lock', 'block'][e.button]] = 0; raw.mouse.drag = 0; });
addEventListener('contextmenu', e => { if (canvasHit(e)) e.preventDefault(); });
addEventListener('wheel', e => { if (canvasHit(e)) raw.wheel += Math.sign(e.deltaY); }, { passive: true });
document.addEventListener('pointerlockchange', () => { const was = input.locked; input.locked = !!document.pointerLockElement; if (was && !input.locked && input.wantLock) input.onUnlock?.(); });
export function setLock(want) { input.wantLock = want; if (!want && document.pointerLockElement) document.exitPointerLock(); }
addEventListener('gamepadconnected', e => { input.padName = e.gamepad.id; input.padType = /054c|dualshock|dualsense|playstation|wireless controller/i.test(e.gamepad.id) ? 'ps' : /057e|nintendo|switch|joy-con/i.test(e.gamepad.id) ? 'switch' : 'xbox'; document.documentElement.dataset.pad = input.padType; input.onPad?.(true, e.gamepad.id); });
addEventListener('gamepaddisconnected', () => { raw.pad = {}; input.lxp = input.lyp = 0; input.onPad?.(false); });
const dz = (x, y, d = .16, pow = 1.6) => { const m = Math.hypot(x, y); if (m < d) return [0, 0]; const k = Math.pow(Math.min(1, (m - d) / (1 - d - .04)), pow) / m; return [x * k, y * k]; };
const mapNonStandard = p => p.mapping === 'standard' ? p.buttons : p.buttons;    // most browsers normalise; unknown pads still use index order
let activePad = null;
export const bump = a => { raw.touch[a] = 2; };                                  // one-frame press from on-screen buttons
export const touchHold = (a, on) => { raw.touch[a] = on ? 1 : 0; if (on) setDev('touch'); };
export const touchMove = (x, y) => { input.tx = x; input.ty = y; setDev('touch'); };
export const touchLook = (dx, dy) => { raw.dx += dx * 1.6; raw.dy += dy * 1.6; };
export function poll(dt) {
  const pads = navigator.getGamepads ? [...navigator.getGamepads()].filter(Boolean) : []; let P = pads.find(p => p.connected && (p.buttons.some(b => b.pressed) || p.axes.some(a => Math.abs(a) > .35))) || pads.find(p => p.index === activePad?.index) || pads[0]; activePad = P || null;
  const h = {}; for (const src of [raw.keys, raw.mouse]) for (const k in src) if (src[k]) h[k] = 1;
  for (const k in raw.touch) { if (raw.touch[k]) h[k] = 1; if (raw.touch[k] === 2) raw.touch[k] = 0; }
  let gx = 0, gy = 0, rx = 0, ry = 0;
  if (P) { const B = mapNonStandard(P); B.forEach((b, i) => { if (b.pressed || b.value > .35) { for (const a of PAD[i] || []) h[a] = 1; setDev('pad'); } });
    [gx, gy] = dz(P.axes[0] || 0, P.axes[1] || 0, .16, 1.1); [rx, ry] = dz(P.axes[2] || 0, P.axes[3] || 0, .14, 1.8); if (Math.hypot(gx, gy, rx, ry) > .3) setDev('pad'); }
  input.sx = rx; input.sy = ry; input.gx = gx; input.gy = gy;
  let x = (h.right ? 1 : 0) - (h.left ? 1 : 0), y = (h.down ? 1 : 0) - (h.up ? 1 : 0); const kl = Math.hypot(x, y) || 1; x /= kl; y /= kl;
  x += gx + (input.device === 'touch' ? input.tx || 0 : 0); y += gy + (input.device === 'touch' ? input.ty || 0 : 0); const m = Math.hypot(x, y); if (m > 1) { x /= m; y /= m; } input.mx = x; input.my = y;
  const inv = input.invert ? -1 : 1; input.lx = raw.dx * .0023 * input.sens + rx * dt * 3.3 * input.padSens; input.ly = (raw.dy * .0021 * input.sens + ry * dt * 2.1 * input.padSens) * inv; input.fx = raw.dx + rx * 26; input.fy = raw.dy + ry * 26; raw.dx = raw.dy = 0; input.wheel = raw.wheel; raw.wheel = 0;
  // stick and dpad as menu directions
  h.navU = h.up || h.dup || gy < -.55; h.navD = h.down || h.ddown || gy > .55; h.navL = h.left || h.dleft || gx < -.55; h.navR = h.right || h.dright || gx > .55;
  for (const k in prev) { input.released[k] = !!prev[k] && !h[k]; } for (const k in h) { input.pressed[k] = !!h[k] && !prev[k]; input.time[k] = h[k] ? (prev[k] ? (input.time[k] || 0) + dt : 0) : 0; } for (const k in input.pressed) if (!h[k]) input.pressed[k] = false;
  for (const k in prev) prev[k] = 0; Object.assign(prev, h); input.held = h;
}
export function rumble(strong, weak, ms) { if (!input.rumbleOn || input.device !== 'pad' || !activePad) return; try { activePad.vibrationActuator?.playEffect?.('dual-rumble', { duration: ms, strongMagnitude: Math.min(1, strong), weakMagnitude: Math.min(1, weak) })?.catch?.(() => {}); } catch {} }
const G = { xbox: { accept: 'A', cancel: 'B', use: 'X', alt: 'X', swap: 'Y', alt2: 'Y', orders: 'LB', ability: 'RB', forms2: 'RB', block: 'LT', attack: 'RT', tactical: 'View', pause: 'Menu', sprint: 'L3', lock: 'R3', jump: 'A', kick: 'B', squads: 'D-pad ◂▸', all: 'D-pad ▴', tabL: 'LB', tabR: 'RB' },
  ps: { accept: '✕', cancel: '○', use: '□', alt: '□', swap: '△', alt2: '△', orders: 'L1', ability: 'R1', forms2: 'R1', block: 'L2', attack: 'R2', tactical: 'Create', pause: 'Options', sprint: 'L3', lock: 'R3', jump: '✕', kick: '○', squads: 'D-pad ◂▸', all: 'D-pad ▴', tabL: 'L1', tabR: 'R1' },
  switch: { accept: 'B', cancel: 'A', use: 'Y', alt: 'Y', swap: 'X', alt2: 'X', orders: 'L', ability: 'R', forms2: 'R', block: 'ZL', attack: 'ZR', tactical: '−', pause: '+', sprint: 'LS', lock: 'RS', jump: 'B', kick: 'A', squads: 'D-pad ◂▸', all: 'D-pad ▴', tabL: 'L', tabR: 'R' },
  kbm: { accept: 'Enter', cancel: 'Esc', use: 'F', alt: 'F', swap: 'X', alt2: 'X', orders: 'Q', ability: 'C', forms2: 'Tab', block: 'RMB', attack: 'LMB', tactical: 'M', pause: 'Esc', sprint: 'Shift', lock: 'T', jump: 'Space', kick: 'E', squads: '1–8', all: '0', tabL: 'Q', tabR: 'E', forms: 'Tab' } };
export const glyph = a => (input.device === 'pad' ? G[input.padType] : G.kbm)[a] || a;
