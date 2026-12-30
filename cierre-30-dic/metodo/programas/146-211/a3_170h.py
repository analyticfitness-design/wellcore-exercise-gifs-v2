"""170 hombre: un solo tramo limpio (16 abajo -> 27 arriba), sin el pedazo de barra, rojo al reves corregido. [f]"""
import sys,numpy as np,cv2
from reparar import *;from pose import *;from a3_24 import en;import orilla
F,_=leer('g/elevacion-de-piernas-captain-chair.webp');F=verde(F[16:28]).astype(np.uint8);n0,H0,W0=F.shape[:3];e=W0/560;Y,X=np.mgrid[:H0,:W0]/e
P=[pre(f) for f in F]
def z(L,b):m=np.zeros((H0,W0),np.uint8);cv2.fillPoly(m,[(np.array(L)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b*e)[...,None]
N=P[1];O=P[10];o=lambda a:a[...,:3];g=(o(N)*[.3,.59,.11]).sum(2,keepdims=True)
al=np.clip((Y-(273-3))/6,0,1)[...,None];OFF=o(O)*(1-al)+(g*.34+6)*al
ln={0:[(296,292),(330,296),(352,295)],5:[(296,291),(330,295),(352,293)],7:[(296,290),(330,292),(352,288)],8:[(296,281),(330,284),(352,279)],9:[(296,275),(330,274),(352,271)],11:[(296,273),(330,271),(352,269)]};ks=sorted(ln)
ab=z([(300,196),(325,192),(350,196),(354,230),(352,270),(349,296),(312,297),(303,262),(302,230)],2.2)
o_=[]
for i,p in enumerate(P):
    l=[[np.interp(i,ks,[ln[k][j][c] for k in ks]) for c in(0,1)] for j in range(3)];m=ab*z([(270,150),(270,l[0][1])]+l+[(380,l[2][1]),(380,150)],1.1)
    sk=cv2.dilate((((o(p)[...,0]-o(p)[...,2])>45)&(o(p)[...,1]>75)).astype(np.uint8),np.ones((3,3)));v=.32+.68*i/11
    c=OFF+(o(N)-OFF)*v*1.0;q=p.copy();q[...,:3]=o(p)*(1-m)+np.minimum(c,p[...,3:])*m
    r=q[int(64.3*e),int(252*e):int(300*e),3];E=252+np.argmax(r>140)/e
    b=z([(228,64.8),(E-.2,64.8),(E-.1,70),(E,76),(E+1,81),(E+2.6,85),(E+4,89),(228,89)],.25);q=q*(1-b)
    o_.append(q.astype(np.float32))
B=[cv2.warpAffine(cv2.GaussianBlur(q,(0,0),.6),np.float32([[.96/e,0,10],[0,.96/e,12]]),(560,752),flags=cv2.INTER_CUBIC).clip(0,255) for q in o_]
np.save('va3/B170.npy',np.array(B,np.float16))
if len(sys.argv)>1:guardar(np.stack([des(b) for b in B]),80,'va3/f170h.webp')

def tapa(r):
    r=np.asarray(r,np.float32).copy();a=r[...,3].clip(0,255);c=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(11,11)));h=c-a;h[:330]=0;h[h<8]=0
    A=np.maximum(a,1)[...,None];w=(a>235).astype(np.float32)[...,None];rgb=r[...,:3]/A*255*w
    q=cv2.GaussianBlur(rgb,(0,0),3)/np.maximum(cv2.GaussianBlur(w[...,0],(0,0),3)[...,None],1e-3)
    h=h[...,None]/255;r[...,:3]+=q.clip(0,255)*h;r[...,3]+=h[...,0]*255;return r
if len(sys.argv)==1:
    B=[b.astype(np.float32) for b in B];n=108;t=[2.4+(10.6-2.4)*np.clip(ciclo(i,n,(0,0),(.42,1),(.55,1),(.97,0))+.0*i,0,1) for i in range(n)];t=np.clip(np.array(t)+.12*np.sin(np.arange(n)*2*np.pi/n*3),0,11)
    R=en(B,t,False,8)
    try:np.save('va3/R170.npy',np.array(R,np.float16))
    except Exception as x:print(x)
    R=[tapa(r) for r in R];guardar(np.stack([orilla.orilla(des(r)) for r in R]),[42,42,41]*(n//3),'rC/elevacion-de-piernas-captain-chair.webp',90)
