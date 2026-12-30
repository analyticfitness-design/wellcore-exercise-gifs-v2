cd /home/user/w
mkdir -p /tmp/d2_h4; rm -f /tmp/d2_h4/o[0-9]*.npy /tmp/d2_h4/fin
for r in "0 57" "57 114"; do set -- $r; LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_hd.py $1 $2 > /tmp/d2_h4/o_$1.log 2>&1 & done; wait
python3 d2_save.py /tmp/d2_h4 sentadilla-profunda-sostenida && echo FIN > /tmp/d2_h4/fin
