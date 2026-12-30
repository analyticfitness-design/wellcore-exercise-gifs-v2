"""175 Pallof press. python3 b2_175r.py h|m [prueba u1,u2]"""
import sys,numpy as np,cv2
from PIL import Image
from b2_lib import *
from pose import ciclo
from reparar import guardar
from a3_vfi import medio
import importlib
q=sys.argv[1];H=importlib.import_module('b2_175'+q)
K=[H.pose_pecho(),H.pose_media(),H.pose_media2(),H.pose_fuera()];KU=H.KU
AT=[H.atadura((296,232),.97),H.atadura((324,231),.97),H.atadura((352,230),1.0)]
if hasattr(H,'ATADURAS'):AT=H.ATADURAS
_MEM={}
def cuerpo(u):
    j=min(int(np.searchsorted(KU,u,'right'))-1,2);j=max(j,0);t=(u-KU[j])/(KU[j+1]-KU[j]);n=10;t=round(min(max(t,0),1)*n)/n
    if (j,t) not in _MEM:
        o=medio(K[j],K[j+1],t).astype(np.float32)
        if 0<t<1:
            al=np.maximum(o[...,3:],1);rgb=o[...,:3]/al*255;x=np.clip((o[...,3:]-50)/120,0,1);n=x*x*(3-2*x)*255
            o=np.concatenate([np.clip(rgb,0,255)*n/255,n],2).astype(np.float32)
        _MEM[(j,t)]=o
    return _MEM[(j,t)]
COL=H.columna()
def cable(p,a):
    L=np.zeros((752*3,560*3,4),np.uint8);p3=(int(p[0]*3),int(p[1]*3));a3=(int(a[0]*3),int(a[1]*3))
    cv2.line(L,p3,a3,(22,22,24,255),8,cv2.LINE_AA);cv2.line(L,(p3[0],p3[1]-2),(a3[0],a3[1]-2),(78,80,84,255),2,cv2.LINE_AA)
    l=cv2.resize(L,(560,752),interpolation=cv2.INTER_AREA).astype(np.float32);return l
def cuadro(u,v):
    f=cuerpo(u).astype(np.float32)
    f=H.musculo(f,v)
    if hasattr(H,'agarre'):f=H.agarre(f,u)
    a=np.array([np.interp(u,KU,[p[0] for p in AT]),np.interp(u,KU,[p[1] for p in AT])])
    o=H.sobre(f,COL);o=H.sobre(cable(H.POLEA,a),o)
    o=cv2.warpAffine(o,np.float32([[1,0,getattr(H,'CENTRO',58)],[0,1,0]]),(560,752),flags=cv2.INTER_LINEAR)
    return H.des(o)
if len(sys.argv)>2:
    us=[float(x) for x in sys.argv[2].split(',')]
    S=[cuadro(u,1.0) for u in us];ver(S,f'v/b2_175{q}_p.jpg',z=1.2,caja=(0,0,560,752));sys.exit()
n=96;o=[]
for i in range(n):
    # empuja 1,1 s, sostiene 1,2 s, vuelve 1,1 s
    u=min(max(ciclo(i,n,(0,0),(.08,0),(.36,1),(.65,1),(.92,0),(1,0)),0),1)
    u=.004+.992*u+.004*np.sin(6*np.pi*i/n)
    v=ciclo(i,n,(0,.62),(.3,.85),(.45,1.0),(.66,1.0),(.9,.68),(1,.62))+.025*np.sin(8*np.pi*i/n)
    o.append(cuadro(min(max(u,0),1),min(v,1.0)))
guardar(np.stack(o),[42,42,41]*(n//3),f'rE/pallof-press-en-polea{"-mujer" if q=="m" else ""}.webp',90);print('ok')
