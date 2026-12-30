cd /home/user/w
rm -rf /tmp/d2_fh2; mkdir -p /tmp/d2_fh2
python3 - <<'PY'
pass
PY
for i in 0 1; do LP_NUM_THREADS=1 OMP_NUM_THREADS=1 GIRO=94 python3 d2_fh2.py $(seq $i 2 113) > /tmp/d2_fh2/log$i 2>&1 & done; wait
python3 d2_save.py /tmp/d2_fh2 flexor-de-cadera-media-rodilla-en-el-piso && echo FIN > /tmp/d2_fh2/fin
