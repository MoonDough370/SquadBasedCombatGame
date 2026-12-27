// Everything the rules need to know: factions, troops, mounts, formations, orders.
export const FACTIONS = {
  ashkeep: { name: 'Ashkeep', adj: 'Ashkeeper', race: 'human', color: [0.47, 0.10, 0.09], ui: '#c8372f', hero: 'ash_hero', biome: 'meadow', blurb: 'Oath-bound knights and drilled footmen. Solid line, heavy horse.',
    troops: ['ash_levy', 'ash_foot', 'ash_halb', 'ash_arch', 'ash_xbow', 'ash_knight'], names: ['Rowan', 'Aldric', 'Maren', 'Osric', 'Edda', 'Hale'], title: 'Marshal' },
  halftusk: { name: 'Halftusk', adj: 'Halftusk', race: 'ork', color: [0.05, 0.36, 0.36], ui: '#1fa39b', hero: 'ork_hero', biome: 'steppe', blurb: 'Hard-hitting orks, quick goblins, wolf riders and a troll or two.',
    troops: ['gob_skirm', 'gob_arch', 'ork_raider', 'ork_berserk', 'gob_rider', 'troll'], names: ['Grusk', 'Mogra', 'Urzak', 'Shagga', 'Brukk'], title: 'Warboss' },
  sylvan: { name: 'Sylvan Court', adj: 'Sylvan', race: 'elf', color: [0.10, 0.33, 0.14], ui: '#4fae5a', hero: 'elf_hero', biome: 'forest', blurb: 'The finest bows in the world, behind a wall of leaf shields.',
    troops: ['elf_warden', 'elf_blade', 'elf_ranger', 'elf_rider'], names: ['Ilyra', 'Thalen', 'Caelis', 'Sorrel', 'Ferion'], title: 'Warden-Queen' },
  khazdur: { name: 'Khazdur', adj: 'Khazdur', race: 'dwarf', color: [0.09, 0.19, 0.46], ui: '#4a79d8', hero: 'dw_hero', biome: 'snow', blurb: 'Slow, armoured and nearly impossible to shift. Bring powder.',
    troops: ['dw_axe', 'dw_hammer', 'dw_gun', 'dw_rider'], names: ['Durga', 'Balrik', 'Hilda', 'Thrain', 'Orsik'], title: 'Thane' },
  hollow: { name: 'The Hollow', adj: 'Hollow', race: 'undead', color: [0.21, 0.10, 0.34], ui: '#9468d8', hero: 'necro', biome: 'blight', blurb: 'Bone ranks that never lose heart, led by those who raised them.',
    troops: ['sk_spear', 'sk_sword', 'sk_arch', 'wight', 'sk_rider'], names: ['Vhal', 'Morwen', 'Ossian', 'Nerezza'], title: 'Necromancer' },
  horned: { name: 'Horned Host', adj: 'Horned', race: 'beast', color: [0.55, 0.33, 0.07], ui: '#dd9a2b', hero: 'gor_hero', biome: 'desert', blurb: 'Beastfolk who fight best at a dead run. Minotaurs break lines.',
    troops: ['gor_raider', 'gor_spear', 'gor_shaman', 'minotaur'], names: ['Kharn', 'Ghorra', 'Vashka', 'Torr'], title: 'Herdlord' },
  free: { name: 'Free Company', adj: 'Free', race: 'human', color: [0.72, 0.66, 0.52], ui: '#e8dcbc', hero: 'captain', biome: 'meadow', blurb: 'Sellswords under a raven banner. Yours, if you can pay them.',
    troops: ['free_sword', 'free_veteran', 'free_hunter', 'bandit'], names: ['the Captain'], title: 'Captain' },
};
// cls: line, spear, shock, arch, cav, mage, monster, hero.  spd = run speed in m/s, arm = armour 0..100
const u = (name, fac, cls, tier, hp, arm, spd, dmg, type, skill, cost, x = {}) => ({ name, fac, cls, tier, hp, arm, spd, dmg, type, skill, cost, shield: 0, ...x });
const bow = (dmg, vel, acc, ammo, x = {}) => ({ kind: 'arrow', dmg, vel, acc, ammo, ...x });
export const UNITS = {
  ash_levy:   u('Levy Spears', 'ashkeep', 'spear', 1, 80, 14, 4.6, 24, 'pierce', .22, 20, { style: 'pole', up: ['ash_foot', 'ash_arch'] }),
  ash_foot:   u('Footmen', 'ashkeep', 'line', 2, 105, 42, 4.4, 30, 'cut', .42, 45, { shield: 190, up: ['ash_halb', 'ash_knight'] }),
  ash_halb:   u('Halberdiers', 'ashkeep', 'shock', 3, 115, 58, 4.3, 46, 'pierce', .55, 80, { antiCav: 1.6 }),
  ash_arch:   u('Longbowmen', 'ashkeep', 'arch', 2, 80, 16, 4.8, 20, 'cut', .30, 50, { ranged: bow(34, 52, .72, 26), melee: 'sword_shield', up: ['ash_xbow'] }),
  ash_xbow:   u('Crossbowmen', 'ashkeep', 'arch', 3, 92, 38, 4.4, 22, 'blunt', .35, 75, { ranged: bow(58, 62, .84, 20, { kind: 'bolt' }), melee: 'greatsword' }),
  ash_knight: u('Knights of the Gate', 'ashkeep', 'cav', 4, 135, 74, 4.2, 46, 'pierce', .66, 160, { shield: 210, mount: 'warhorse' }),
  ash_hero:   u('Sir Rowan Ashkeep', 'ashkeep', 'hero', 5, 330, 78, 4.7, 62, 'cut', .85, 0, { ride: 'warhorse' }),
  gob_skirm:  u('Goblin Pack', 'halftusk', 'spear', 1, 62, 8, 5.2, 20, 'pierce', .22, 14, { shield: 90, up: ['gob_rider', 'gob_arch'] }),
  gob_arch:   u('Goblin Bows', 'halftusk', 'arch', 1, 58, 6, 5.2, 15, 'cut', .20, 28, { ranged: bow(24, 44, .60, 28), melee: 'spear_shield' }),
  ork_raider: u('Ork Raiders', 'halftusk', 'line', 2, 150, 34, 4.5, 38, 'cut', .40, 60, { shield: 200, up: ['ork_berserk'] }),
  ork_berserk:u('Berserkers', 'halftusk', 'shock', 3, 165, 16, 5.1, 60, 'cut', .52, 90, { fury: 1 }),
  gob_rider:  u('Wolf Riders', 'halftusk', 'cav', 3, 80, 24, 5.0, 30, 'pierce', .45, 95, { shield: 100, mount: 'wolf' }),
  troll:      u('Stone Troll', 'halftusk', 'monster', 5, 1150, 46, 4.2, 120, 'blunt', .45, 420, { sweep: 3 }),
  ork_hero:   u('Grusk Halftusk', 'halftusk', 'hero', 5, 440, 60, 4.7, 78, 'cut', .82, 0, {}),
  elf_warden: u('Leaf Wardens', 'sylvan', 'spear', 2, 95, 42, 5.0, 33, 'pierce', .60, 62, { shield: 170, up: ['elf_blade', 'elf_rider'] }),
  elf_blade:  u('Moonblades', 'sylvan', 'shock', 3, 100, 48, 5.2, 50, 'cut', .74, 100, { style: 'pole' }),
  elf_ranger: u('Rangers', 'sylvan', 'arch', 3, 82, 20, 5.3, 27, 'cut', .52, 85, { ranged: bow(40, 60, .90, 30), melee: 'sword_shield' }),
  elf_rider:  u('Stag Lancers', 'sylvan', 'cav', 4, 108, 52, 4.8, 42, 'pierce', .72, 165, { shield: 160, mount: 'stag' }),
  elf_hero:   u('Queen Ilyra', 'sylvan', 'hero', 5, 300, 60, 5.4, 58, 'cut', .95, 0, { ride: 'stag' }),
  dw_axe:     u('Clan Axes', 'khazdur', 'line', 2, 130, 62, 3.9, 35, 'cut', .50, 72, { shield: 260, up: ['dw_hammer', 'dw_rider'] }),
  dw_hammer:  u('Hammerers', 'khazdur', 'shock', 4, 145, 78, 3.8, 58, 'blunt', .62, 130, {}),
  dw_gun:     u('Thunderers', 'khazdur', 'arch', 3, 110, 40, 3.9, 26, 'blunt', .38, 100, { ranged: bow(74, 118, .80, 18, { kind: 'shot' }), melee: 'twohand' }),
  dw_rider:   u('Boar Lancers', 'khazdur', 'cav', 4, 140, 70, 3.9, 46, 'pierce', .60, 170, { shield: 220, mount: 'boar' }),
  dw_hero:    u('Thane Durga', 'khazdur', 'hero', 5, 420, 86, 4.0, 74, 'cut', .86, 0, { ride: 'boar' }),
  sk_spear:   u('Bone Pikes', 'hollow', 'spear', 1, 72, 16, 4.0, 25, 'pierce', .26, 22, { shield: 140, undead: 1, up: ['sk_sword'] }),
  sk_sword:   u('Barrow Guard', 'hollow', 'line', 2, 88, 28, 4.1, 30, 'cut', .36, 42, { shield: 150, undead: 1, up: ['wight', 'sk_rider'] }),
  sk_arch:    u('Hollow Archers', 'hollow', 'arch', 2, 66, 8, 4.1, 18, 'cut', .28, 44, { ranged: bow(32, 50, .66, 34), melee: 'sword_shield', undead: 1 }),
  wight:      u('Wights', 'hollow', 'shock', 4, 170, 68, 4.2, 62, 'cut', .70, 145, { undead: 1, fear: 1 }),
  sk_rider:   u('Pale Riders', 'hollow', 'cav', 4, 112, 54, 4.4, 44, 'pierce', .60, 155, { shield: 160, mount: 'skhorse', undead: 1, fear: 1 }),
  necro:      u('Vhal the Unburied', 'hollow', 'hero', 5, 280, 30, 4.4, 40, 'blunt', .70, 0, { ranged: { kind: 'skull', dmg: 60, vel: 30, acc: .9, ammo: 999, splash: 2.6 }, undead: 1, caster: 1, fear: 1 }),
  gor_raider: u('Gor Raiders', 'horned', 'line', 2, 125, 18, 5.3, 35, 'cut', .42, 50, { shield: 130, up: ['gor_spear', 'gor_shaman'] }),
  gor_spear:  u('Glaive Gors', 'horned', 'shock', 3, 130, 26, 5.3, 48, 'cut', .52, 78, { antiCav: 1.35 }),
  gor_shaman: u('Shamans', 'horned', 'mage', 3, 92, 10, 4.9, 24, 'blunt', .35, 120, { ranged: { kind: 'fire', dmg: 46, vel: 26, acc: .82, ammo: 40, splash: 2.4 }, melee: 'staff', caster: 1 }),
  minotaur:   u('Minotaur', 'horned', 'monster', 5, 820, 32, 5.6, 104, 'cut', .55, 380, { sweep: 3, charge: 1 }),
  gor_hero:   u('Kharn Redhoof', 'horned', 'hero', 5, 430, 58, 5.3, 80, 'blunt', .84, 0, {}),
  free_sword: u('Company Swords', 'free', 'line', 1, 95, 24, 4.7, 27, 'cut', .36, 30, { shield: 150, up: ['free_veteran', 'free_hunter'] }),
  free_veteran:u('Veterans', 'free', 'line', 3, 125, 60, 4.5, 36, 'cut', .62, 85, { shield: 230 }),
  free_hunter:u('Huntsmen', 'free', 'arch', 2, 84, 16, 4.9, 22, 'cut', .36, 52, { ranged: bow(33, 54, .78, 28), melee: 'sword_shield' }),
  bandit:     u('Brigands', 'free', 'shock', 1, 84, 10, 4.9, 27, 'cut', .28, 16, { up: ['free_sword'] }),
  captain:    u('The Captain', 'free', 'hero', 5, 340, 62, 5.0, 52, 'cut', .85, 0, { shield: 420, ride: 'horse' }),
};
for (const [id, d] of Object.entries(UNITS)) d.id = id;
export const MOUNTS = {
  horse:    { name: 'Horse', hp: 190, arm: 8, walk: 1.7, trot: 4.6, run: 11.5, acc: 5.5, turn: 2.4, mass: 6, seat: 0.02, r: .62, len: 1.15, voice: 'horse' },
  warhorse: { name: 'Destrier', hp: 260, arm: 40, walk: 1.7, trot: 4.5, run: 10.6, acc: 4.6, turn: 2.1, mass: 7.5, seat: 0.02, r: .66, len: 1.2, voice: 'horse' },
  wolf:     { name: 'War wolf', hp: 150, arm: 6, walk: 1.6, trot: 4.6, run: 11.2, acc: 8.0, turn: 3.4, mass: 4, seat: 0.0, r: .5, len: .95, voice: 'wolf', bite: 22 },
  stag:     { name: 'Great stag', hp: 180, arm: 14, walk: 1.7, trot: 4.8, run: 12.4, acc: 7.0, turn: 3.0, mass: 5, seat: 0.02, r: .56, len: 1.1, voice: 'horse' },
  boar:     { name: 'War boar', hp: 290, arm: 36, walk: 1.5, trot: 4.0, run: 9.4, acc: 6.0, turn: 2.6, mass: 7, seat: 0.0, r: .6, len: .95, voice: 'boar' },
  skhorse:  { name: 'Bone steed', hp: 150, arm: 22, walk: 1.7, trot: 4.6, run: 11.4, acc: 5.5, turn: 2.4, mass: 5, seat: 0.02, r: .6, len: 1.15, voice: 'horse' },
};
export const DIRS = ['u', 'r', 'd', 'l'];                                   // overhead, right to left, thrust, left to right
export const DMG = { cut: { arm: 1.0, dir: { u: 1.15, r: 1, l: 1, d: .85 } }, pierce: { arm: .62, dir: { u: .9, r: .8, l: .8, d: 1.2 } }, blunt: { arm: .48, dir: { u: 1.2, r: 1, l: 1, d: .8 } } };
// sp = file spacing, rk = rank spacing (metres), def / move modify the men in it
export const FORMATIONS = {
  line:    { name: 'Line', sp: 1.35, rk: 1.6, ranks: 3, def: 1, spd: 1, tip: 'Three ranks, wide front.' },
  shield:  { name: 'Shield wall', sp: .82, rk: 1.05, ranks: 3, def: .55, spd: .55, wall: 1, tip: 'Locked shields. Slow, and very hard to break.' },
  loose:   { name: 'Loose', sp: 2.9, rk: 2.6, ranks: 2, def: 1, spd: 1.05, tip: 'Spread out against arrows and fire.' },
  circle:  { name: 'Ring', sp: 1.0, rk: 1.2, ranks: 2, def: .8, spd: .6, ring: 1, tip: 'Faces every way. Good with bows inside.' },
  square:  { name: 'Square', sp: .95, rk: 1.15, ranks: 0, def: .7, spd: .7, brace: 1, tip: 'Deep block that stops cavalry.' },
  wedge:   { name: 'Wedge', sp: 1.5, rk: 1.7, ranks: 0, def: 1, spd: 1.08, wedge: 1, tip: 'Drives a point through a line.' },
  column:  { name: 'Column', sp: 1.2, rk: 1.4, ranks: 0, files: 4, def: 1.1, spd: 1.15, tip: 'Four abreast, for marching and gates.' },
  scatter: { name: 'Scatter', sp: 4.2, rk: 4, ranks: 3, def: 1, spd: 1.1, jitter: 1, tip: 'Every blade for itself.' },
};
export const FORMATION_ORDER = ['line', 'shield', 'loose', 'wedge', 'column', 'square', 'circle', 'scatter'];
export const ORDERS = {
  charge:  { name: 'Charge', icon: 'swords', sfx: 'order_charge' }, follow: { name: 'Follow me', icon: 'follow', sfx: 'order_follow' }, hold: { name: 'Hold here', icon: 'hold', sfx: 'order_hold' }, move: { name: 'Move to mark', icon: 'flag', sfx: 'order_move' },
  advance: { name: 'Advance', icon: 'up', sfx: 'order_move' }, back: { name: 'Fall back', icon: 'down', sfx: 'order_back' }, face: { name: 'Face that way', icon: 'face', sfx: 'order_hold' }, fire: { name: 'Hold / free fire', icon: 'bow', sfx: 'order_hold' },
};
export const ORDER_WHEEL = ['charge', 'advance', 'move', 'face', 'hold', 'back', 'follow', 'fire'];
export const CLASS_NAME = { line: 'Infantry', spear: 'Spears', shock: 'Shock', arch: 'Ranged', cav: 'Cavalry', mage: 'Casters', monster: 'Monsters', hero: 'Champion' };
export const CLASS_FORM = { line: 'line', spear: 'line', shock: 'line', arch: 'loose', cav: 'wedge', mage: 'loose', monster: 'loose' };
export const DIFF = { easy: { name: 'Squire', in: .5, skill: -.12 }, normal: { name: 'Soldier', in: .75, skill: 0 }, hard: { name: 'Warlord', in: 1.0, skill: .12 } };
export const BIOMES = {
  meadow: { name: 'Meadow', sky: ['noon', 'dawn', 'sunset'], amb: 'amb_meadow' }, steppe: { name: 'Steppe', sky: ['sunset', 'noon', 'overcast'], amb: 'amb_meadow' }, forest: { name: 'Old forest', sky: ['noon', 'dawn', 'overcast'], amb: 'amb_forest' },
  snow: { name: 'Snowfield', sky: ['overcast', 'dawn', 'noon'], amb: 'amb_snow' }, blight: { name: 'Blightmoor', sky: ['blight', 'night', 'overcast'], amb: 'amb_blight' }, desert: { name: 'Red desert', sky: ['noon', 'sunset', 'dawn'], amb: 'amb_desert' },
};
