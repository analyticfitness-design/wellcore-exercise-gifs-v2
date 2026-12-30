#!/bin/bash
# espera a que termine el hombre de la banda y sigue
while pgrep -f "python3 a2_banda.py h" >/dev/null; do sleep 2; done
python3 a2_silvia.py jm > va2/lj.txt 2>&1
