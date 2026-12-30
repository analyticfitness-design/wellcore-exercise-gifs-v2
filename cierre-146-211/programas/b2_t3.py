import sys,numpy as np;from b2_lib import *;import importlib
m=importlib.import_module('b2_176');q=sys.argv[1];c,p=m.cargar(q);PL={k:m.placa(p,c,k) for k in ('near','far')};PZ={k:m.piezas(p,c[k]) for k in ('near','far')}
from pose import des
S=[des(m.cuadro(c,p,PL,PZ,0,t,0)) for t in (.4,.7,1.)]+[des(m.cuadro(c,p,PL,PZ,1.,0,0))]
ver(S,f'v/b2_176{q}_fin.jpg',z=2.,caja=(20,200,360,560))
