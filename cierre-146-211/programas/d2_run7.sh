cd /home/user/w
rm -f /tmp/d2_lib3_h/o*.npy /tmp/d2_lib3_h/fin
for r in "0 30" "30 60" "60 90" "90 120"; do set -- $r; LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_lib3.py h $1 $2 > /tmp/d2_lib3_h/o_$1.log 2>&1 & done; wait
python3 d2_save2.py /tmp/d2_lib3_h libro-abierto 120 && echo FIN > /tmp/d2_lib3_h/fin
