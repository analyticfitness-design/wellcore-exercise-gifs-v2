cd /home/user/w
for i in 0 1; do LP_NUM_THREADS=1 python3 d2_ma.py pre $i 2 > /tmp/d2_m/pre$i.log 2>&1 & done; wait
for r in "0 38" "38 76" "76 114"; do LP_NUM_THREADS=1 python3 d2_ma.py $r > /tmp/d2_m/o_${r%% *}.log 2>&1 & done; wait
python3 d2_save.py /tmp/d2_m sentadilla-profunda-sostenida-mujer && echo FIN > /tmp/d2_m/fin
