# Warhost audio

Everything is synthesised with numpy / scipy / numba. No samples, no downloads.

    cd art/audio
    PY=/home/user/tools/py/bin/python
    $PY build.py                      # everything (about 7 min, single process)
    $PY build.py sfx pack             # rebuild one-shots only; also: loops, music, music_menu, ...
    $PY verify.py                     # decode the MP3s, check offsets, seams, clipping, budget

Renders are cached as .npy in `$WARHOST_AUDIO_CACHE` (default `/tmp/warhost_audio_cache`); `pack` needs a full cache.

| file | what |
|---|---|
| `dsp.py` | noise shaping, filters, modal / Karplus-Strong synthesis, impulse responses, limiter, LUFS, MP3 I/O |
| `voice.py` | glottal source + formant tract; human, elf, dwarf, ork, beast, undead utterances |
| `sfx.py` | all one-shots, `@sfx(name, variations, loudness, gain, category)` |
| `ambience.py` | loop beds, built in circular buffers |
| `inst.py` | strings, brass, choir, plucked, flute, throat drone, drums |
| `music.py` | the six pieces as note text, mix and master |
| `analyze.py` | waveform + spectrogram contact sheets |

Sounds are seeded by name, so renders are repeatable. To get a different take, change the seed string or the variation count.
Output: `game/assets/audio/*.mp3`, `sfx.json` (index used by the engine), `manifest.json` (sizes).
