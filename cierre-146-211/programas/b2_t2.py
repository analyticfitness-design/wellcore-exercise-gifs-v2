import sys,numpy as np;from b2_lib import *;import importlib
m=importlib.import_module('b2_176');q=sys.argv[1];c,p=m.cargar(q);PL={k:m.placa(p,c,k) for k in ('near','far')};PZ={k:m.piezas(p,c[k]) for k in ('near','far')}
from pose import des
S=[des(m.cuadro(c,p,PL,PZ,t,0,0)) for t in (.33,.66,1.)]
ver(S,f'v/b2_176{q}_codo.jpg',z=3.4,caja=(200,300,360,460))
S=[des(m.cuadro(c,p,PL,PZ,0,t,0)) for t in (.33,.66,1.)]
ver(S,f'v/b2_176{q}_codo2.jpg',z=3.4,caja=(30,240,190,440))
