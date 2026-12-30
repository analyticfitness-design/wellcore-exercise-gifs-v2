"""hombre para el 166: patada-de-gluteo-en-cuadrupedia (cuadro 0, volteado) + rueda y puño de la de mujer"""
import numpy as np,cv2
from reparar import *;from pose import *;from a3_piso import carga,mayor,lienzo;from a3_susp import limpia
from a3_trx import sobre
v=lambda L:[(x/3.5+20,y/3.5+190) for x,y in L]
G=1.5
def hombre():
    from a3_166 import mujer,z
    f=carga('patada-de-gluteo-en-cuadrupedia',0)[:,::-1].copy();f=mayor(f,90);p=pre(f);p=cv2.resize(p,None,fx=G*560/p.shape[1],fy=G*560/p.shape[1],interpolation=cv2.INTER_CUBIC).clip(0,255);H,W=p.shape[:2]
    p=p*(1-z(H,W,v([(1367,900),(1700,900),(1700,1190),(1250,1190),(1250,1046),(1367,1046)]),.9));p=limpia(p,3)
    cad,kn,ho,wr=v([(700,330),(745,960),(1285,250),(1332,1046)]);cue=v([(1420,230)])[0]
    fijo=v([(80,1090),(60,900),(240,960),(210,740),(480,940),(745,1050),(640,1030),(600,850),(560,1020),(420,830)]);mus=v([(590,770),(850,780),(650,900),(840,920)]);pel=v([(530,400),(600,280),(560,700),(790,250),(870,480),(840,720),(700,500)])
    tor=v([(1000,170),(1000,475),(1180,100),(1130,460),(950,300),(1100,300)]);cab=v([(1500,140),(1780,130),(1740,320),(1590,375),(1480,370),(1660,60)]);bra=v([(1205,520),(1370,500),(1300,520),(1225,640),(1375,640),(1230,760),(1385,760),(1310,760),(1255,880),(1378,880),(1290,980),(1366,980),(1332,1046)])
    hm=z(H,W,v([(1405,100),(1500,20),(1900,20),(1900,420),(1440,420),(1440,335),(1395,300)]),2.5);he=p*hm;p=p*(1-z(H,W,v([(1475,20),(1900,20),(1900,420),(1452,420),(1452,250)]),.8))
    # etapa 1: brazo a 68 grados y torso un poco arriba
    g1,a1=-6,-21;R=lambda L,c,g,d=(0,0):gira(L,c,g,*d);h=R([ho],cad,g1)[0];d=h-np.array(ho);B=R(bra,ho,a1,d);T=R(tor,cad,g1);C=gira(R(cab,cad,g1),R([cue],cad,g1)[0],4);nu=v([(1440,170),(1440,300),(1390,200)]);nq=R(nu,cad,g1);P=fijo+mus+pel+tor+nu+bra;Q=fijo+mus+pel+list(T)+list(nq)+list(B)
    he=deforma(he.astype(np.float32),cab,list(C));p=deforma(p.astype(np.float32),P,Q);w=B[-1]
    m=mujer();e=m.shape[1]/560;Y,X=np.mgrid[:m.shape[0],:m.shape[1]]/e;ux,uy=np.cos(np.radians(66)),np.sin(np.radians(66));s=(X-446.5)*ux+(Y-479)*uy;D=np.hypot(X-466.6,Y-518)
    lado=(X-446.5)*uy-(Y-479)*ux;m=m*np.where(D<43.8,1,np.clip(s*e/5+.5,0,1)*(lado<11.5)*(D<70))[...,None]
    k=1.13;A=np.float32([[k*G/e,0,(w[0]-446.5*k)*G],[0,k*G/e,(w[1]-479*k-2)*G]]);m=cv2.warpAffine(m.astype(np.float32),A,(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
    pk=(m[...,0]-m[...,2]>45)[...,None];m[...,:3]=np.where(pk,m[...,:3]*np.array([.86,.80,.74]),m[...,:3]).astype(np.float32);m[...,:3]*=np.array([1.0,1.0,1.0],np.float32);ru=(466.6*k+w[0]-446.5*k,518*k+w[1]-479*k-2);r=43.4*k
    p=sobre(m,p).astype(np.float32);t=lambda L:[tuple(x) for x in L];rw=[(ru[0]+r*np.cos(a),ru[1]+r*np.sin(a)) for a in np.radians(range(0,360,45))]+[ru,(w[0]+3,w[1]+12)]
    c=dict(cad=cad,kn=kn,ho=tuple(h),ru=ru,gm=(-1,10),gt=(-3,17),gc=-.75,fijo=fijo,mus=mus,pel=pel,tor=t(T)+t(nq),cab=t(C),cue=tuple(R([cue],cad,g1)[0]),bra=t(B[:-3])+t(nq)*0,rue=rw)
    return p,dict(c,he=he),(.82,2,95),[t(R(v([(890,340),(980,380),(1080,400),(1150,440),(1120,465),(1000,478),(890,470)]),cad,g1*.8))]
