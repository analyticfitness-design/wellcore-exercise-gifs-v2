#!/bin/bash
# cola.sh: dos obreros toman claves de cola.txt (una por línea)
cd /root/w/t3
o(){ while true; do k=$(flock .cl sh -c 'head -1 cola.txt; sed -i 1d cola.txt'); [ -z "$k" ] && { sleep 5; continue; }; echo "$k $(date +%H:%M) empieza" >> cola.log; python3 t81.py $k > log-$k 2>&1 && echo "$k $(date +%H:%M) ok" >> cola.log || echo "$k FALLA" >> cola.log; done; }
o & o & wait
