"""giro ruso hombre: giro-ruso-sentado-en-bosu sin el bosu. python3 a3_171h.py [k]"""
import sys,numpy as np,cv2
from reparar import *;from pose import *;from a3_24 import en;import orilla
F,_=leer('g/giro-ruso-sentado-en-bosu.webp');F=verde(F)
s=np.stack([cv2.resize(pre(f),(140,188),interpolation=cv2.INTER_AREA) for f in F])
b=min(((np.abs(s[i]-s[i+l]).mean(),i,l) for l in range(33,40) for i in range(0,97-l)));print(b)
_,i0,L=b;H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32)
C=np.array([(217,430),(240,444),(262,458.5),(280,468),(298,473.5),(330,476.5),(355,474),(375,467),(389,456),(397,443),(401,434),(406,427),(414,421)],float)
def cuerpo(f):
    P=np.vstack([C,[(600,421),(600,760),(195,760),(195,520),(190,450)]]);m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(P*16).round().astype(np.int32)],1,cv2.LINE_8,4)
    s=f[...,:3].astype(int);pi=((s[...,0]-s[...,2]>28)&(X>400)&(Y<421)).astype(np.uint8);m[cv2.dilate(pi,np.ones((5,5)))>0]=0
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),.9);f=f.copy();f[...,3]=(f[...,3]*(1-np.clip((m-.3)/.4,0,1))).astype(np.uint8)
    z=(X<175)&(Y>400);a=f[...,3].astype(float);f[...,3]=np.where(z,np.clip((a-20)*2.4,0,255),a).astype(np.uint8);return f
G=np.stack([cuerpo(F[i]) for i in range(i0,i0+L)])
if sys.argv[1:]==['k0']:guardar(G,80,'va3/k171h.webp');sys.exit()

K={0:[(192,92),(232,98),(285,128),(318,146),(296,178),(274,182),(245,148),(196,120)],2:[(195,98),(240,108),(285,128),(308,150),(290,185),(272,180),(245,150),(196,122)],4:[(194,88),(230,96),(262,122),(310,140),(290,182),(272,178),(243,148),(196,120)],
6:[(196,88),(225,94),(258,92),(312,115),(306,160),(275,182),(243,150),(196,122)],8:[(204,72),(235,84),(270,98),(320,106),(312,155),(276,185),(245,152),(198,124)],10:[(208,84),(240,80),(280,84),(320,92),(318,150),(276,185),(246,152),(200,124)],
12:[(210,86),(240,76),(280,76),(318,84),(312,150),(275,185),(246,152),(200,124)],14:[(212,90),(232,72),(270,66),(305,66),(300,140),(274,185),(246,152),(204,124)],16:[(212,100),(230,72),(270,66),(302,66),(298,140),(274,185),(246,152),(204,124)]}
ks=sorted(K);fb=fibras((H,W),70)
def rojo(i):
    t=i if i<=16 else max(32-i,0);p=[[190+np.interp(t,ks,[K[k][j][0] for k in ks])/1.269,270+np.interp(t,ks,[K[k][j][1] for k in ks])/1.269] for j in range(8)]
    x=pre(G[i]);m=pol(H,W,[p],3.2)*(x[...,3]/255)*np.clip((x[...,:3].max(2)-62)/30,0,1);z=encender(x/255.,[(m,fb,.85)],.95-.2*t/16);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z*255
R=[rojo(i).astype(np.float32) for i in range(L)]
if sys.argv[1:]==['k']:guardar(np.stack([des(r) for r in R]),80,'va3/k171h.webp');sys.exit()
n=108;R=en(R,np.arange(n)*L/n,True,4)
A=cv2.getRotationMatrix2D((300,400),-10,.93);A[:,2]+=(-10,10)
o=np.stack([orilla.orilla(des(cv2.warpAffine(r,A.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)*1.)) for r in R]);guardar(o,[42,42,41]*(n//3),'rC/giro-ruso-abdominal.webp',90)
