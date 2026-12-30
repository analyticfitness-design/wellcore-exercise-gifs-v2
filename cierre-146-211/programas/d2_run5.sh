cd /home/user/w
q=$1; name=$2
rm -rf /tmp/d2_lib3_$q; mkdir -p /tmp/d2_lib3_$q
for i in 0 1; do LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_lib3.py $q pre $i 2 > /tmp/d2_lib3_$q/pre$i.log 2>&1 & done; wait
for r in "0 30" "30 60" "60 90" "90 120"; do set -- $r; LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_lib3.py $q $1 $2 > /tmp/d2_lib3_$q/o_$1.log 2>&1 & done; wait
python3 d2_save2.py /tmp/d2_lib3_$q $name 120 && echo FIN > /tmp/d2_lib3_$q/fin
