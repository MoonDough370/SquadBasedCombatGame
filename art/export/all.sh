#!/bin/bash
# export every built unit + clip set, 3 at a time
cd "$(dirname "$0")"; OUT=$PWD/../../game/assets/units; ls /home/user/work/units | grep -v '^h_\|^t_' > /home/user/work/names; ls /home/user/work/clips | sed 's/\.pkl//;s/^/clip_/' >> /home/user/work/names
xargs -P 3 -n 8 sh -c '/home/user/tools/py/bin/python raw.py "$@" >/dev/null && node pack.mjs '$OUT' "$@"' _ < /home/user/work/names
