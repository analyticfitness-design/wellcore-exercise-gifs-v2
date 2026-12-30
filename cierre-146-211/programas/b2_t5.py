import sys,numpy as np;from b2_lib import *;import importlib
m=importlib.import_module('b2_176');q=sys.argv[1];c,p=m.cargar(q);PL={k:m.placa(p,c,k) for k in ('near','far')};PZ={k:m.piezas(p,c[k]) for k in ('near','far')}
from pose import des
S=[des(PL['near']),des(m.cuadro(c,p,PL,PZ,1.,0,.9))]
ver(S,f'v/b2_176{q}_z.jpg',z=6,caja=(240,370,340,460))
