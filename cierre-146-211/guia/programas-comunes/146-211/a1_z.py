"""acercamiento: python3 a1_z.py salida '(caja en 560)' '[cuadros]' k cols nombre [rejilla]"""
import sys
from a1_base import *
F=carga(sys.argv[6]);ver([F[i] for i in eval(sys.argv[3])],sys.argv[1],int(sys.argv[5]),float(sys.argv[4]),int(sys.argv[7]) if len(sys.argv)>7 else 20,caja=eval(sys.argv[2]))
