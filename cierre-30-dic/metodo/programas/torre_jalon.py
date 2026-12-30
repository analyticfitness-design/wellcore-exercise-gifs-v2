"""Jalón al pecho supino (mujer): la torre se borraba. Se arma una vez con los momentos en que se ve entera, y las pesas suben lo mismo que baja la barra."""
import numpy as np,cv2
from reparar import detras
e=1.251
def pol(H,W,p,s=.8):
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(np.array(p)*e).astype(np.int32)],1);return cv2.GaussianBlur(m.astype(np.float32),(0,0),s)
gris=lambda f:(f[...,:3].max(-1).astype(int)-f[...,:3].min(-1)<30)
def linea(L,a,b,g,c=(52,54,57)):
    m=np.zeros(L.shape[:2],np.uint8);cv2.line(m,tuple(int(v*16) for v in a),tuple(int(v*16) for v in b),255,g,cv2.LINE_AA,4);L[...,:3]=np.where(m[...,None]>0,np.array(c,np.uint8),L[...,:3]);L[...,3]=np.maximum(L[...,3],m)
def torre(F,G):
    n,H,W,_=F.shape;d=667/800*0+0
    A=F[8].copy();Z=F[0].copy()
    # A: torre del momento 8 (la barra ya bajó); el tramo de poste y de guía que tapan la barra y el brazo se copia de más arriba
    p0,p1=int(240*e),int(276*e);ya,yb=int(196*e),int(236*e);t=A[ya:yb,p0:p1].copy()
    for y in range(int(236*e),int(442*e),yb-ya):
        k=min(yb-ya,int(442*e)-y);A[y:y+k,p0:p1]=t[:k]
    m=np.zeros((H,W),np.float32)
    for p in ([(150,25),(302,25),(302,75),(272,75),(272,442),(240,442),(240,185),(150,185)],[(190,474),(228,474),(228,434),(312,434),(312,512),(190,512)],[(50,665),(290,665),(290,745),(50,745)],[(205,590),(275,590),(275,745),(205,745)]):m=np.maximum(m,pol(H,W,p))
    A[...,3]=(A[...,3]*m*((gris(A))|(A[...,:3].max(-1)<70))).round();a=A[...,3].astype(float);A[...,3]=np.clip((a-70)*255/110,0,255)
    # la pata y la silla: de cada punto, el momento en que se ve más
    al=F[...,3].argmax(0);B=np.take_along_axis(F,al[None,...,None],0)[0];mb=pol(H,W,[(420,585),(650,585),(650,840),(540,840),(530,650),(420,640)]);b=B[...,3].astype(float);pata=pol(H,W,[(540,650),(582,650),(610,818),(622,822),(622,832),(558,830),(560,818),(572,816)],.7);b=np.maximum(np.clip((b-60)*255/80,0,255),pata*255)
    q=pata>.5;Lm=np.array([46,48,51]);B=B.astype(float);B[...,:3]=np.where(q[...,None],.35*cv2.GaussianBlur(B[...,:3],(0,0),2.5)+.65*Lm*(np.clip(1.25-np.abs(((np.arange(W)[None]/e-561)-(np.arange(H)[:,None]/e-650)*.19)-2)/26,.6,1.25))[...,None],B[...,:3]);B[...,3]=np.where(pol(H,W,[(530,662),(610,662),(650,700),(650,840),(530,840)])>.5,pata*255,b*np.maximum(mb,pata));B=B.clip(0,255).astype(np.uint8)
    fija=detras(B[None],A)[0]
    # pesas en reposo (momento 0), partidas: suben las seis de arriba
    c=int(545*e);S=Z.copy();S[...,3]=(S[...,3]*pol(H,W,[(131,428),(219,428),(219,664),(131,664)])).round();S[...,3]=np.where(gris(S),S[...,3],0);s=S[...,3].astype(float);S[...,3]=np.clip((s-60)*255/90,0,255)
    for y in range(int(462*e),int(514*e)):S[y,int(184*e):int(214*e)]=S[y,int(150*e):int(150*e)+int(214*e)-int(184*e)]
    # lo que tapa la rodilla se completa con la fila de encima
    x0,x1=int(134*e),int(217*e);f=int(470*e);r0,r1=int(466*e),int(514*e)
    for y in range(int(514*e),int(660*e)):
        w=r0+(y-r0)%(r1-r0);S[y,x0:x1]=np.where(S[y,x0:x1,3:]<250,S[w,x0:x1],S[y,x0:x1])
    arriba,abajo=S.copy(),S.copy();arriba[c:]=0;abajo[:c]=0
    g=[cv2.cvtColor(x[...,:3],cv2.COLOR_RGB2GRAY)*(x[...,3]>128)+230*(x[...,3]<=128) for x in F];g=[x.astype(np.uint8) for x in g];tx,ty=int(114*e),int(148*e);T=g[0][ty:ty+int(42*e),tx:tx+int(34*e)];Y=[]
    for x in g:
        v=x[:int(420*e),int(90*e):int(170*e)];Y.append(cv2.minMaxLoc(cv2.matchTemplate(v,T,cv2.TM_CCOEFF_NORMED))[3][1])
    Y=np.array(Y,float)-Y[0];Y=cv2.GaussianBlur(np.r_[Y,Y,Y].astype(np.float32)[:,None],(1,0),1.)[...,0][n:2*n] if 0 else Y
    o=[];print('baja la barra',Y.round().astype(int))
    for i in range(n):
        u=G[i].copy();sub=Y[i];er=np.zeros((H,W),bool);er[int(372*e):int(516*e),int(100*e):int(258*e)]=1;er[int(516*e):int(664*e),int(100*e):int(236*e)]=1;er[int(182*e):int(380*e),int(164*e):int(187*e)]=1;er&=(gris(u)|(u[...,3]<200));er[int(516*e):,int(222*e):]&=False
        u[...,3]=np.where(er,0,u[...,3]);v=u[...,:3].max(-1);w=pol(H,W,[(530,654),(600,654),(650,700),(650,840),(530,840)])>.5;u[...,3]=np.where(w,0,u[...,3])
        L=np.zeros((H,W,4),np.uint8)
        for x in (150,200):linea(L,(x*e,(300)*e),(x*e,600*e),3,(74,76,80)) if 0 else linea(L,(x*e,470*e-sub),(x*e,600*e),3,(74,76,80))
        linea(L,(175*e,180*e),(175*e,436*e-sub),4,(84,86,90))
        up=cv2.warpAffine(arriba,np.float32([[1,0,0],[0,1,-sub]]),(W,H));P=detras(abajo[None],L)[0];P=detras(up[None],P)[0];P=detras(fija[None],P)[0]
        k=np.interp(sub/e,[0,125,180],[0,1,2]);cx,cy=np.interp(k,[0,1,2],[303,316,324]),np.interp(k,[0,1,2],[104,220,272]);C=np.zeros((H,W,4),np.uint8);linea(C,(284*e,58*e),(cx*e,cy*e),3);P=detras(P[None],C)[0]
        o.append(detras(u[None],P)[0])
    return np.stack(o)
