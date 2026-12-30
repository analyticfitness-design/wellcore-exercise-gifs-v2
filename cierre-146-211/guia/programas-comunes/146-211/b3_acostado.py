"""187 vacuum acostado boca arriba. python3 b3_acostado.py h|m [foto]
Cuerpo de puente-de-gluteo (cadera abajo). El antebrazo y la mano del piso se suben al abdomen (capas rigidas);
el abdomen se hunde y la mano baja con el."""
import sys,numpy as np,cv2
from reparar import leer,guardar,verde
from pose import *
import orilla

def poli(H,W,P,b=.8,circ=()):
    e=W/560;z=np.zeros((H,W),np.uint8)
    if len(P):cv2.fillPoly(z,[(np.array(P,float)*e*16).round().astype(np.int32)],255,cv2.LINE_AA,4)
    for x,y,r in circ:cv2.circle(z,(int(x*e*16),int(y*e*16)),int(r*e*16),255,-1,cv2.LINE_AA,4)
    z=z.astype(np.float32)/255
    return cv2.GaussianBlur(z,(0,0),b) if b else z
def hueso(p,A,B,A2,B2,largo=None):
    """lleva el segmento A-B a A2-B2 sin cambiar el ancho (p premultiplicada)"""
    H,W=p.shape[:2];e=W/560;A,B,A2,B2=[np.array(v,float)*e for v in(A,B,A2,B2)]
    u=B-A;L=np.linalg.norm(u);u/=L;n=np.array([-u[1],u[0]]);v=B2-A2;M=np.linalg.norm(v);v/=M;m=np.array([-v[1],v[0]])
    R=np.outer(v,u)*(M/L)+np.outer(m,n);T=np.c_[R,A2-R@A]
    return cv2.warpAffine(p,T.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def rota(p,c,g,d=(0,0),s=1.):
    H,W=p.shape[:2];e=W/560;A=cv2.getRotationMatrix2D((c[0]*e,c[1]*e),g,s);A[:,2]+=(d[0]*e,d[1]*e)
    return cv2.warpAffine(p,A.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
def sobre(a,b):  # a encima de b
    return a+b*(1-a[...,3:]/255)

C=dict(
 h=dict(src='puente-de-gluteo-bodyweight',i=0,n='vacuum-acostado-boca-arriba',pelo=[(492,346,552,385)],
   E=(366,446),re=17.5,Wr=(282,448.5),rw=10.8,
   fore=[(282,438),(300,437),(316,436),(332,431),(346,429.5),(366,428),(366,465),(353,465.5),(334,465),(316,462),(300,459),(282,459)],
   mano=[(285,438),(269,439.5),(249,440.5),(234,444),(221,450),(213,454),(214,458),(222,461),(228,465),(250,465),(278,460),(285,459)],
   mat=(148,180),
   mus=[[(299,378),(312,371),(330,370),(342,374),(347,390),(346,412),(340,427),(322,430),(304,426),(296,404)]]),
 m=dict(src='puente-de-gluteo-bodyweight-mujer',i=48,n='vacuum-acostado-boca-arriba-mujer',
   E=(237,432),re=15.8,Wr=(330,438.7),rw=10.2,
   fore=[(237,416),(250,417.5),(277,422),(299,425),(311,425),(330,428),(330,446.6),(316,447.2),(299,448.6),(277,449.8),(249.5,449),(237,448)],
   mano=[(328,428.5),(337,430),(355,430),(365,430.5),(372,434),(383,439.5),(394,444),(403,449),(401,451),(392,453),(382,453.5),(360,451.5),(337,449),(329,446.8)],
   mus=[[(238,373),(256,370),(276,372),(283,386),(282,414),(274,432),(260,430),(254,417),(241,411),(233,398),(233,382)]]),
 )
def prepara(q):
    c=C[q];F,_=leer('g/'+c['src']+'.webp');f=verde(F[c['i']][None])[0];H,W=f.shape[:2];e=W/560
    n,l,st,_=cv2.connectedComponentsWithStats((f[...,3]>40).astype(np.uint8));k=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3)))==0]=0
    for x0,y0,x1,y1 in c.get('pelo',()):
        r=f[int(y0*e):int(y1*e),int(x0*e):int(x1*e)];v=r[...,:3].astype(int);z=(v.min(-1)>95)&(v.max(-1)-v.min(-1)<45);z=cv2.dilate(z.astype(np.uint8),np.ones((3,3)))>0;r[...,:3][z]=(22,17,15)
    return c,f
def man_h(c,f):
    H,W=f.shape[:2];e=W/560;p=pre(f);E=c['E'];Wr=c['Wr']
    piel=cv2.GaussianBlur(cv2.dilate(((f[...,0].astype(int)-f[...,2]>16)&(f[...,3]>60)).astype(np.uint8),np.ones((2,2))).astype(np.float32),(0,0),.7)
    fo=p*(poli(H,W,c['fore'],.7,[(E[0],E[1],c['re']),(Wr[0],Wr[1],c['rw'])])*piel)[...,None]
    ma=p*(poli(H,W,c['mano'],.7,[(Wr[0],Wr[1],c['rw'])])*piel)[...,None]
    # colchoneta donde estaba el brazo
    quita=np.maximum(poli(H,W,c['fore'],0,[(Wr[0],Wr[1],c['rw'])]),poli(H,W,c['mano'],0,[(Wr[0],Wr[1],c['rw'])]))
    quita=cv2.dilate((quita>.3).astype(np.uint8),np.ones((9,9))).astype(np.float32)
    quita*=1-poli(H,W,[],0,[(E[0],E[1],c['re'])])
    Y,X=np.mgrid[:H,:W].astype(np.float32);a,b=[v*e for v in c['mat']];L=b-a;t=np.abs(((X-a)%(2*L))-L);src=cv2.remap(p,(a+t).astype(np.float32),Y,cv2.INTER_LINEAR)
    # no traer sombra de los tenis
    q=cv2.GaussianBlur(quita,(0,0),1.)[...,None];body=p*(1-q)+src*q
    return body,fo,ma
def man_m(c,f):
    H,W=f.shape[:2];e=W/560;E=c['E'];Wr=c['Wr']
    for x0,y0,x1,y1 in [(303,376,322,394)]:   # logo del short
        r=f[int(y0*e):int(y1*e),int(x0*e):int(x1*e)];v=r[...,:3].astype(int);z=cv2.dilate((v.max(-1)>52).astype(np.uint8),np.ones((5,5)));r[...,:3]=cv2.inpaint(r[...,:3].copy(),z,4,cv2.INPAINT_TELEA)
    p=pre(f)
    piel=cv2.GaussianBlur(cv2.dilate(((f[...,0].astype(int)-f[...,2]>18)&(f[...,3]>60)).astype(np.uint8),np.ones((2,2))).astype(np.float32),(0,0),.7)
    fo=p*(poli(H,W,c['fore'],.7,[(E[0],E[1],c['re']),(Wr[0],Wr[1],c['rw'])])*piel)[...,None]
    ma=p*(poli(H,W,c['mano'],.7,[(Wr[0],Wr[1],c['rw'])])*piel)[...,None]
    quita=np.maximum(poli(H,W,c['fore'],0,[(Wr[0],Wr[1],c['rw'])]),poli(H,W,c['mano'],0,[(Wr[0],Wr[1],c['rw'])]))
    quita=cv2.dilate((quita>.3).astype(np.uint8),np.ones((9,9)))
    quita[poli(H,W,[],0,[(E[0],E[1],c['re'])])>.5]=0
    body=p.copy();xs=np.arange(W)/e;yb=np.interp(xs,[230,262,300,340,356,368,378,388,395,400,404],[447,444,446,446,444,440,434,425,417,405,380])*e
    Y=np.arange(H,dtype=np.float32)
    for x in range(W):
        ys=np.where(quita[:,x]>0)[0]
        if not len(ys):continue
        a=ys[0];b=yb[x];col=p[:,x]
        src=np.clip(2*a-2-ys,0,H-1);v=col[src].copy();t=np.clip((ys-a)/max(b-a,1),0,1)[:,None]
        v[:,:3]*=1-.5*t**1.3;al=np.clip(b-ys,0,1)[:,None];body[ys,x]=v*al
    Ym=np.arange(H)[:,None]*np.ones((1,W));xm=np.ones((H,1))*xs[None];debajo=np.clip(Ym-yb[None,:]+.5,0,1)*((xm>330)&(xm<420)&(Ym>400*e));body=body*(1-debajo)[...,None]
    body=body.astype(np.float32);z=quita.astype(np.float32);z=cv2.GaussianBlur(z,(0,0),2.2);suave_=cv2.GaussianBlur(body,(0,0),.9)
    body=body*(1-quita[...,None])+suave_*quita[...,None]
    return body.astype(np.float32),fo,ma
def go(q,foto=False):
    c,f=prepara(q);H,W=f.shape[:2];e=W/560
    body,fo,ma=globals()['capas_'+q](c,f)
    n=108;o=[];E=c['E'];Wr=c['Wr'];Y,X=np.mgrid[:H,:W].astype(np.float32)/e
    cuerpo_rgb=des(body);sat=cuerpo_rgb[...,0].astype(int)-cuerpo_rgb[...,2]
    pi=cv2.GaussianBlur(((sat>28)&(cuerpo_rgb[...,3]>200)).astype(np.float32),(0,0),1.2)
    m=pol(H,W,c['mus'],6)*pi;fb=fibras((H,W),84,fino=1.8,largo=30)
    S=c['somb'];hu=np.exp(-((X-S[0])/S[2])**2-((Y-S[1])/S[3])**2)*pi
    R=c['reborde'];cl=np.exp(-((X-R[0])/R[2])**2-((Y-R[1])/R[3])**2)*pi
    for i in ([0,54] if foto else range(n)):
        t_=i/n
        d=ciclo(i,n,(0,0),(.13,-.4),(.44,1),(.74,1),(.98,0));v,r=max(d,0),max(-d,0)
        resp=.045*np.sin(2*np.pi*t_*9)*v+.04*np.sin(2*np.pi*t_*2)*(1-v)
        k=v+resp;s=r
        tx=encender(body/255.,[(m,fb,.9)],.34+.66*v).astype(np.float32)
        tx[...,:3]*=(1-.36*v*hu+.13*v*cl)[...,None];tx[...,:3]=np.minimum(tx[...,:3],tx[...,3:])
        P=[a for a,_,_ in c['mueve']]+c['fijo']
        Q=[(a[0]+b[0]*k+s*z[0],a[1]+b[1]*k+s*z[1]) for a,b,z in c['mueve']]+c['fijo']
        g=deforma((tx*255).astype(np.float32),P,Q)
        W2=np.array(c['W0'],float)+(np.array(c['W1'])-c['W0'])*k+np.array(c['Wi'])*s
        f2=hueso(fo,E,Wr,E,W2)
        h2=rota(ma,Wr,c['gm'][0]+(c['gm'][1]-c['gm'][0])*k,tuple(W2-Wr))
        # sombra de contacto y mano lejana
        brazo=sobre(h2,f2);so=cv2.warpAffine(brazo[...,3],np.float32([[1,0,-3*e],[0,1,4*e]]),(W,H));so=cv2.GaussianBlur(so,(0,0),3*e)/255
        g=g.copy();g[...,:3]*=(1-.34*so*(g[...,3]/255))[...,None]
        lej=rota(ma,Wr,c['gm'][0]+(c['gm'][1]-c['gm'][0])*k+c['lej'][2],tuple(W2-Wr+c['lej'][:2]));lej=lej.copy();lej[...,:3]*=.79;lej=cv2.GaussianBlur(lej,(0,0),.5*e)
        g=sobre(lej,g) if c['lej_atras']=='no' else sobre(g,lej) if c['lej_atras']=='detras' else sobre(lej,g)
        o.append(sobre(brazo,g))
    K=c['k'];sal=[]
    for x in o:
        z=cv2.GaussianBlur(x.astype(np.float32),(0,0),.33*e)
        z=cv2.warpAffine(z,np.float32([[K/e,0,280*(1-K)],[0,K/e,376*(1-K)+c['dy']]]),(560,752),flags=cv2.INTER_CUBIC).clip(0,255)
        z[...,:3]=np.minimum(z[...,:3],z[...,3:]);sal.append(orilla.orilla(des(z)))
    sal=np.stack(sal)
    guardar(sal,80 if foto else [42,42,41]*(n//3),(f'v/b3_f_{c["n"]}' if foto else f'rF/{c["n"]}')+'.webp',90)

C['h'].update(
  # (punto, hundido, al tomar aire)
  mueve=[((292,362),(0,7),(0,-2)),((304,361),(1,19),(0,-5)),((318,358),(1,25),(0,-7)),((332,357),(1,25),(0,-7)),((344,355),(0,17),(0,-5)),
         ((356,351),(0,2),(0,-3)),((374,348),(0,-4),(0,-2)),((390,354),(0,-3),(0,-1)),
         ((306,386),(1,11),(0,-3)),((324,385),(1,13),(0,-4)),((340,382),(0,9),(0,-3))],
  fijo=[(296,430),(320,431),(342,432),(364,432),(290,400),(292,428),(280,352),(262,339),(250,310),(200,300),(150,330),(100,400),(60,430),
        (366,385),(372,405),(385,425),(400,440),(430,410),(440,376),(470,360),(500,420),(550,450),(20,470),(200,470),(300,475),(400,475),(500,475),(100,250),(450,280),(280,300),(220,420)],
  somb=(322,372,27,17),reborde=(357,372,7,20),
  W0=(330,366),W1=(322,383),Wi=(0,-4),gm=(-3,-8),lej=np.array([7,-9,-3.]),lej_atras='si',k=.955,dy=0)
C['m'].update(
  mueve=[((230,361),(0,6),(0,-2)),((242,363),(0,18),(0,-5)),((254,367),(0,23),(0,-6)),((266,369),(0,23),(0,-6)),((278,369),(0,19),(0,-5)),
         ((290,368),(0,9),(0,-3)),((302,366),(0,2),(0,-1)),((214,358),(0,-3),(0,-1)),((198,349),(0,-4),(0,-2)),
         ((246,390),(0,11),(0,-3)),((262,392),(0,13),(0,-4)),((278,390),(0,9),(0,-3))],
  fijo=[(220,446),(250,445),(280,446),(310,446),(340,446),(370,444),(318,366),(330,385),(315,420),(350,390),(385,400),(225,405),(232,425),(280,430),(205,425),(180,420),(170,390),(190,385),
        (222,372),(90,380),(60,420),(20,440),(120,400),(342,336),(400,300),(450,260),(480,380),(520,440),(450,440),(150,300),(300,280),(20,500),(200,500),(300,500),(400,500),(540,500),(100,250)],
  somb=(258,382,25,17),reborde=(231,369,6,17),
  W0=(300,366),W1=(304,382),Wi=(0,-4),gm=(8,11),lej=np.array([9,-8,-3.]),lej_atras='si',k=.955,dy=0)
capas_h=man_h;capas_m=man_m
if __name__=='__main__':
    for q in sys.argv[1]:go(q,len(sys.argv)>2)
