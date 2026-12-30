import sys,numpy as np;from b2_lib import *;import importlib
m=importlib.import_module('b2_176');q=sys.argv[1];c,p=m.cargar(q);PL={k:m.placa(p,c,k) for k in ('near','far')};PZ={k:m.piezas(p,c[k]) for k in ('near','far')}
from pose import des
S=[des(m.cuadro(c,p,PL,PZ,0,0,.9)),des(m.cuadro(c,p,PL,PZ,1.,0,.9)),des(m.cuadro(c,p,PL,PZ,0,1.,.9))]
ver(S,f'v/b2_176{q}_core.jpg',z=2.,caja=(60,200,380,460))
