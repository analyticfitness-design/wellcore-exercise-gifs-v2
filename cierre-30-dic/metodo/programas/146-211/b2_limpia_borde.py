"""borra columnas sueltas pegadas al borde derecho/izquierdo/inferior de una animación mía."""
import sys,numpy as np
from reparar import leer,guardar
for r in sys.argv[1:]:
    F,D=leer(r);n=int((F[:,:,[0,1,2,3,-4,-3,-2,-1],3]>40).sum())
    F[:,:,:4]=0;F[:,:,-4:]=0;F[:,-4:]=0
    guardar(F,D,r,92);print(r,'pixeles borrados',n)
