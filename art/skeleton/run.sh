#!/bin/bash
# run.sh sculpt|atlas|bake : the slow stages, four processes at a time. SK_WORK holds the intermediates, PY the python with bpy.
cd "$(dirname "$0")"; PY=${PY:-python}; export SK_WORK=${SK_WORK:-/tmp/sk} NUMBA_NUM_THREADS=1; S=${SIZE:-4096}
case $1 in
 sculpt) for k in 0 1 2 3; do $PY sculpt.py $k 4 ${@:2} & done; wait;;
 atlas) $PY atlas.py body 4096 6 & $PY atlas.py sword 2048 5 & $PY cloth.py & wait;;
 bake) rm -f $SK_WORK/bake/*; for k in 0 1 2; do $PY bake.py body $S $k 4 & done; $PY bake.py sword $((S/2)) 0 1; $PY bake.py body $S 3 4; wait; $PY bake.py body $S merge; $PY bake.py sword $((S/2)) merge;;
esac
