"""167 crunch en máquina (mujer): interpola los cuadros limpios; el brazo de la máquina y su manija
son piezas rígidas dibujadas encima. python3 b2_167r.py [prueba u1,u2]"""
import sys,numpy as np,cv2
from PIL import Image
from b2_167b import cuadro,pm,rgba,sobre
from b2_lib import ver
from pose import ciclo
from reparar import guardar
from a3_vfi import medio
IDX=[0,3,5,24,9,12,16];KU=[0,.1,.22,.4,.65,.88,1.0]
# punta libre del mango, puño, collarín (mango cercano)
TIP=[(409,101),(379,121),(343,157),(310,213),(291,275),(276,328),(276,357)]
PUN=[(440,133),(420,144),(390,161),(357,198),(322,244),(309,283),(303,312)]
COL=[(455,128),(436,131),(412,142),(366,170),(332,217),(320,259),(306,273)]
# tubo cercano (bézier del collarín al eje) y tubo lejano (del puño a detrás de la cabeza)
CER=[[(500,122),(503,160),(497,232)],[(492,125),(498,165),(490,232)],[(455,122),(476,145),(479,230)],
     [(400,125),(455,125),(465,230)],[(355,140),(425,125),(455,232)],[(345,150),(420,135),(452,235)],[(325,165),(405,145),(448,238)]]
LEJ=[[(305,132),(340,132),(365,150),(378,180)],[(282,137),(320,132),(350,150),(362,180)],[(258,156),(285,135),(320,138),(350,170)],
     [(218,175),(238,150),(265,145),(300,165)],[(196,198),(218,172),(240,160),(268,170)],[(174,236),(188,208),(205,188),(238,190)],[(170,258),(177,232),(192,214),(232,210)]]
def curva(P):
    P=np.float32(P);t=np.linspace(0,1,80)[:,None]
    return (1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t*t*P[2]+t**3*P[3]
def limpio(j):
    p=cuadro(IDX[j]).copy();c=p[...,:3].astype(np.int16);sat=c.max(2)-c.min(2);lum=c.mean(2);y,x=np.mgrid[:752,:560]
    z=np.zeros((752,560),np.uint8)
    cv2.polylines(z,[curva([COL[j]]+CER[j]).astype(np.int32)],False,1,30)
    cv2.polylines(z,[curva(LEJ[j]).astype(np.int32)],False,1,28)
    cv2.line(z,COL[j],PUN[j],1,24)
    gris=cv2.dilate(((z>0)&(sat<38)&(lum>78)&(p[...,3]>20)).astype(np.uint8),np.ones((3,3),np.uint8))
    g=np.zeros((752,560),np.uint8);cv2.line(g,TIP[j],PUN[j],1,24)
    cv2.circle(g,PUN[j],17,0,-1)
    m=(gris>0)|((g>0)&(sat<34)&(lum<120))
    m&=~((sat>45)&(c[...,0]>70))
    m=m.astype(np.uint8)*255
    rgb=cv2.inpaint(np.ascontiguousarray(p[...,:3]),m,4,cv2.INPAINT_TELEA)
    al=cv2.inpaint(np.ascontiguousarray(p[...,3]),m,4,cv2.INPAINT_TELEA)
    p=np.dstack([rgb,al])
    if j>=3:   # restos grises de la estructura borrosa detrás del brazo lejano
        p[...,3][(x>=180)&(x<=232)&(y>=190)&(y<=258)&(sat<30)&(lum>68)&(lum<200)]=0
    if j==4:
        s=np.zeros((752,560),np.uint8);s[96:130,225:272]=1
        h=(cv2.morphologyEx((p[...,3]>200).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))>0)&(p[...,3]<=200)&(s>0)
        h=h.astype(np.uint8)*255
        p[...,:3]=cv2.inpaint(np.ascontiguousarray(p[...,:3]),h,4,cv2.INPAINT_TELEA);p[...,3][h>0]=255
    return p
K=[pm(limpio(j)) for j in range(len(IDX))]
S=3
def lienzo():return np.zeros((752*S,560*S,4),np.uint8)
def baja(L):return pm(cv2.resize(L,(560,752),interpolation=cv2.INTER_AREA))
def trazo(L,pts,capas):
    for col,gr,dx,dy in capas:
        cv2.polylines(L,[(np.float32(pts)*S+(dx,dy)).astype(np.int32)],False,col,gr,cv2.LINE_AA)
GRIS=(((92,92,96,255),19*S,0,0),((160,160,164,255),16*S,-1,-1),((196,196,199,255),10*S,-4,-4),((222,222,224,255),3*S,-9,-9))
NEGRO=(((8,8,9,255),15*S,0,0),((30,30,33,255),11*S,-1,-2),((66,66,70,255),3*S,-5,-9))
_M={}
def pose(u):
    j=max(0,min(len(KU)-2,int(np.searchsorted(KU,u,'right'))-1));t=(u-KU[j])/(KU[j+1]-KU[j])
    n=max(4,int(round((KU[j+1]-KU[j])*64)));t=round(min(max(t,0),1)*n)/n
    if (j,t) not in _M:_M[(j,t)]=medio(K[j],K[j+1],t)
    f=_M[(j,t)].astype(np.float32)
    mz=lambda A:(1-t)*np.float32(A[j])+t*np.float32(A[j+1])
    tip,pun,col=mz(TIP),mz(PUN),mz(COL)
    L=lienzo();trazo(L,curva(mz(LEJ)),GRIS);o=sobre(f,baja(L))      # lejano: detrás de la figura
    L=lienzo();trazo(L,[pun,col],NEGRO);trazo(L,curva([col]+list(mz(CER))),GRIS)
    trazo(L,[tip,pun],NEGRO)
    cv2.circle(L,tuple((tip*S).astype(int)),int(6.5*S),(20,20,22,255),-1,cv2.LINE_AA)
    cv2.circle(L,tuple((tip*S).astype(int)),int(3*S),(52,52,56,255),-1,cv2.LINE_AA)
    o=sobre(baja(L),o)
    # la mano envuelve el mango: su piel vuelve encima
    a=np.degrees(np.arctan2(*(pun-tip)[::-1]))
    e=np.zeros((752,560),np.uint8);cv2.ellipse(e,(tuple(float(v) for v in pun),(31,44),float(a)),1,-1)
    c=rgba(f)[...,:3].astype(np.int16);piel=(((c[...,0]-c[...,2])>30)&(c[...,0]>75)&(e>0)).astype(np.float32)
    piel=cv2.GaussianBlur(piel,(0,0),.7)[...,None]
    return rgba(f*piel+o*(1-piel))
if len(sys.argv)>1:
    ver([pose(float(u)) for u in sys.argv[1].split(',')],'v/b2_167_p.jpg',z=2,caja=(120,60,520,340));sys.exit()
n=96;o=[]
for i in range(n):
    # se enrolla en 1,5 s, aprieta medio segundo, sube en 1,5 s
    u=ciclo(i,n,(0,0),(.07,0),(.45,1),(.57,1),(.95,0),(1,0))
    o.append(pose(float(min(max(u,0),1))))
guardar(np.stack(o),[42,42,41]*(n//3),'rE/crunch-abdominal-en-maquina-total-mujer.webp',90);print('ok',len(_M))
