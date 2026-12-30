cd /home/user/w
rm -f /tmp/d2_fm/*
for r in "0 29" "29 58" "58 86" "86 114"; do set -- $r; LP_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 d2_fanm.py $(seq $1 $(($2-1))) > /tmp/d2_fm_$1.log 2>&1 & done; wait
python3 d2_save.py /tmp/d2_fm flexor-de-cadera-media-rodilla-en-el-piso-mujer 85 && echo FIN > /tmp/d2_fm/fin
