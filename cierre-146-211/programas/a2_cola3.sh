while pgrep -f "^python3 a2_(banda|silvia).py" >/dev/null; do sleep 2; done
python3 a2_patada.py & python3 a2_banda.py h; wait; python3 a2_banda.py m
