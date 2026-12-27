# Warhost

A fantasy battle game in the spirit of Mount & Blade: raise a warband, command squads in formation, and fight in the front rank yourself. It runs in a browser on WebGL 2, with a controller, a keyboard and mouse, or a touch screen.

![Halftusk](docs/renders/halftusk.jpg)

## Play

```
python3 -m http.server 8123
```

Then open `http://localhost:8123/game/`. There is no build step.

- **Campaign**: ride a modelled map with six warring realms, 27 places, roaming lords and brigands. Hire and promote soldiers, take service, raid, besiege, hold what you take. Win all six towns to finish.
- **Quick battle**: any two armies, from 30 men a side to a few hundred, on six lands at six times of day.
- **Siege**: ladders, a ram, trebuchets, a breach. Storm the walls or hold them.
- **Armoury**: every unit up close, with its animations.

## Controls

| | Controller | Keyboard and mouse |
|---|---|---|
| Move, look | Left stick, right stick | WASD, mouse |
| Attack, with a direction from the look stick or mouse | RT | Left button |
| Block or aim | LT | Right button |
| Order wheel | Hold LB | Hold Q |
| Formation wheel | RB while holding LB | Hold Tab |
| Ability | RB | C |
| Mount, use, climb a ladder | X | F |
| Kick, jump | B, A | E, Space |
| Swap weapon | Y | X |
| Lock on | R3 | T |
| Choose squads | D-pad left and right, up for all | 1 to 8 |
| Let the captains command | D-pad down | Z |
| View from above | View | M |

On a phone, a stick appears under your left thumb and buttons sit under your right.

## The armies

| Realm | |
|---|---|
| Ashkeep | ![Ashkeep](docs/renders/ashkeep.jpg) |
| Halftusk | ![Goblins](docs/renders/goblins.jpg) |
| Sylvan Court | ![Sylvan Court](docs/renders/sylvan.jpg) |
| Khazdur | ![Khazdur](docs/renders/khazdur.jpg) |
| Hollow Crown | ![Hollow Crown](docs/renders/hollow.jpg) |
| Horned Host | ![Horned Host](docs/renders/horned.jpg) |
| Free companies | ![Free companies](docs/renders/company.jpg) |
| Monsters | ![Monsters](docs/renders/monsters.jpg) |

## Where things are

| Folder | |
|---|---|
| `game/` | The game: plain JavaScript modules, one stylesheet, all assets |
| `art/blend/` | Blender files, one per skeleton, with every unit rigged and textured and every animation as an action. Textures link to `game/assets/units`, so keep the folders together |
| `art/units`, `art/lib` | The scripts that sculpt, texture, rig and animate the characters and mounts |
| `art/structures`, `art/nature`, `art/audio` | The scripts for buildings, siege engines, trees, ground, skies, sound and music |
| `art/export` | Game export, Blender files and the renders above |
| `dev/` | Test tools: battle simulator, scripted play with a pretend controller, campaign simulator |

Everything here was made by script: no bought or downloaded models, textures or sounds. The art scripts expect a Python with `bpy`, `numpy`, `scipy` and `opencv`, and some paths in them still point at the machine they were written on.
