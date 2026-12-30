while pgrep -f "a2_cola3.sh" >/dev/null; do sleep 2; done
python3 a2_frances.py ez & python3 a2_frances.py recta; wait
