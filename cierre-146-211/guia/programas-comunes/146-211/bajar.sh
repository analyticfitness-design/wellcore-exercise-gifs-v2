cd /home/user/wellcore-exercise-gifs-v2
for s in "$@"; do [ -s /home/user/w/g/$s.webp ] || git show "HEAD:$s.webp" > /home/user/w/g/$s.webp 2>/dev/null || { rm -f /home/user/w/g/$s.webp; echo NO $s; }; done
