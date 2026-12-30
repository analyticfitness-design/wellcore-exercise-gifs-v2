cd /home/user/w
rm -rf /tmp/d2_m3; mkdir -p /tmp/d2_m3
for i in 0 1; do LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_sq3.py pre $i 2 > /tmp/d2_m3/pre$i.log 2>&1 & done; wait
for r in "0 38" "38 76" "76 114"; do set -- $r; LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_sq3.py $1 $2 > /tmp/d2_m3/o_$1.log 2>&1 & done; wait
python3 d2_save.py /tmp/d2_m3 sentadilla-profunda-sostenida-mujer && echo FIN > /tmp/d2_m3/fin
