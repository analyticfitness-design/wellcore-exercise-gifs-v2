import sys,numpy as np,cv2
from reparar import *;from pose import *;from a3_24 import en;import orilla
F,_=leer('g/giro-ruso-sentado-en-bosu-mujer.webp');F=verde(F)
s=np.stack([cv2.resize(pre(f),(140,188),interpolation=cv2.INTER_AREA) for f in F])
b=min(((np.abs(s[i]-s[i+l]).mean(),i,l) for l in range(42,54) for i in range(0,97-l)));print(b)
_,i0,L=b;H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32)
C0=np.array([(236,418),(248,431),(262,448),(270,458),(280,465.5),(295,469.5),(325,470.5),(355,468.5),(375,462.5),(390,453.5),(397,445),(402,434),(405,420),(409,404)],float)
C1=np.array([(233,420),(245,434),(256,447),(266,458.5),(276,465),(290,468),(325,468.5),(355,466),(375,460.5),(390,451.5),(398,440),(405.5,428),(409.5,414),(413.5,399)],float)
fa=lambda i:float(np.interp(i%48.3,[0,10,25,33,45,48.3],[0,0,1,1,0,0]))
def cuerpo(f,u):
    c=C0*(1-u)+C1*u;P=np.vstack([c,[(600,404),(600,760),(200,760),(200,540),(215,470)]]);m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(P*16).round().astype(np.int32)],1,cv2.LINE_8,4)
    # la mano que cruza a la derecha no se toca
    s=f[...,:3].astype(int);pi=((s[...,0]-s[...,2]>28)&(X>420)).astype(np.uint8);m[cv2.dilate(pi,np.ones((5,5)))>0]=0
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),.9);f=f.copy();f[...,3]=(f[...,3]*(1-np.clip((m-.3)/.4,0,1))).astype(np.uint8);return f
G=np.stack([cuerpo(F[i],fa(i)) for i in range(i0,i0+L)])
q0=lambda k:(k-i0)%L
K0=[(345,332),(365,325),(400,345),(425,352),(405,383),(385,376),(360,362),(337,352)];K1=[(342,318),(375,330),(410,337),(440,342),(416,383),(385,370),(355,354),(338,345)];K2=[(330,308),(360,317),(400,310),(430,308),(415,378),(385,367),(355,354),(330,346)]
cl={q0(2):[np.array(K0)],q0(16):[np.array(K1)],q0(28):[np.array(K2)]}
cl=dict(sorted(cl.items()));G0=G.copy();G=prender(G,cl,lambda i:.85,ang=70,fuerza=.8,borde=5)
# el antebrazo que cruza por delante no se enciende: filo de abajo del brazo por cuadro
Z=[(352,307),(368,317),(391,331),(437,353)];B={0:Z,4:[(350,307),(366,317),(389,331),(434,352)],5:[(346,307),(364,317),(388,330),(430,348)],6:[(335,304),(360,317),(385,329),(423,342)],7:[(334,307),(359,318),(407,335),(425,344)],8:[(336,307),(386,320),(411,332),(434,345)],9:[(340,303),(367,314),(394,330),(435,337)],10:[(340,290),(367,300),(394,308),(435,315)],35:[(336,306),(367,316),(394,331),(435,345)],36:[(334,308),(359,321),(413,344),(436,360)],38:[(349,306),(366,317),(389,331),(434,351)],40:Z,42:Z}
ks=sorted(B)
for i in range(L):
    if 10<i<35:continue
    l=np.array([[np.interp(i,ks,[B[k][j][c] for k in ks]) for c in(0,1)] for j in range(4)]);m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.vstack([l,[(500,l[3][1]-25),(480,230),(300,230),(l[0][0]-8,l[0][1]-14)]])*16).round().astype(np.int32)],1,cv2.LINE_8,4)
    m=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.1)[...,None];G[i,...,:3]=(G[i,...,:3]*(1-m)+G0[i,...,:3]*m).astype(np.uint8)
if len(sys.argv)>1:guardar(G,80,'va3/k171.webp');sys.exit()
P=[pre(g) for g in G];n=108;T=np.arange(n)*L/n;R=en(P,T,True,4);np.save('va3/R171.npy',np.asarray(R,np.float32).astype(np.float16))
A=cv2.getRotationMatrix2D((300,400),-10,.93);A[:,2]+=(-14,10)
o=[des(cv2.warpAffine(r,A.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)*1.) for r in R]
o=np.stack([orilla.orilla(f) for f in o])
for i,f in enumerate(o): # restos claros entre el cuello y la cola
    c=f[...,:3].astype(int);w=((c.min(2)>135)&(c.max(2)-c.min(2)<48)&(X>463)&(X<486)&(Y>240)&(Y<277)&(34<i)&(i<76)).astype(np.uint8);f[cv2.dilate(w,np.ones((3,3)))>0,3]=0
guardar(o,[42,42,41]*(n//3),'rC/giro-ruso-abdominal-mujer.webp',90)
