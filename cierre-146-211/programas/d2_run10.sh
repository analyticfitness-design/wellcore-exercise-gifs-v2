cd /home/user/w
rm -rf /tmp/d2_h3; mkdir -p /tmp/d2_h3/v2
for r in "40 41 42 43 44 45 46 47 48 49 50" "51 52 53 54 55 56 57 58 59 60"; do LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_hm3.py $r > /tmp/d2_h3/log_${r%% *} 2>&1 & done; wait
for r in "0 38" "38 76" "76 114"; do set -- $r; LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_ha3.py $1 $2 > /tmp/d2_h3/o_$1.log 2>&1 & done; wait
python3 d2_save.py /tmp/d2_h3/v2 sentadilla-profunda-sostenida && echo FIN > /tmp/d2_h3/fin
