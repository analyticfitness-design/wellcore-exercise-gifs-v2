"""167 crunch en máquina (mujer): interpola los cuadros limpios. python3 b2_167r.py [prueba u1,u2]"""
import sys,numpy as np,cv2
from PIL import Image
from b2_167b import cuadro,pm,rgba
from b2_lib import ver
from pose import ciclo
from reparar import guardar
from a3_vfi import medio
IDX=[0,3,5,24,9,12,16];KU=[0,.1,.22,.4,.65,.88,1.0]
K=[pm(cuadro(i)) for i in IDX]
_M={}
def pose(u):
    j=max(0,min(len(KU)-2,int(np.searchsorted(KU,u,'right'))-1));t=(u-KU[j])/(KU[j+1]-KU[j])
    n=max(4,int(round((KU[j+1]-KU[j])*64)));t=round(min(max(t,0),1)*n)/n
    if (j,t) not in _M:_M[(j,t)]=medio(K[j],K[j+1],t)
    return rgba(_M[(j,t)])
if len(sys.argv)>1:
    ver([pose(float(u)) for u in sys.argv[1].split(',')],'v/b2_167_p.jpg',z=1.2,caja=(0,0,560,752));sys.exit()
n=96;o=[]
for i in range(n):
    # se enrolla en 1,5 s, aprieta medio segundo, sube en 1,5 s
    u=ciclo(i,n,(0,0),(.07,0),(.45,1),(.57,1),(.95,0),(1,0))
    o.append(pose(float(min(max(u,0),1))))
guardar(np.stack(o),[42,42,41]*(n//3),'rE/crunch-abdominal-en-maquina-total-mujer.webp',90);print('ok',len(_M))
