#!/bin/bash
# par.sh script args... : run "script arg" for each arg, 3 at a time
s=$1; shift; printf '%s\n' "$@" | NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 xargs -P 3 -I{} /home/user/tools/py/bin/python $s {}
