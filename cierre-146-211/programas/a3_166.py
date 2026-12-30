"""166 rueda arrodillado: una pose, la rueda rueda en el piso y el brazo la sigue. python3 a3_166.py m|h [f]"""
import sys,numpy as np,cv2
from reparar import *;from pose import *;from a3_piso import carga,mayor,logo,sale,lienzo;from a3_susp import limpia;from a3_trx import sobre
S=1.179;u=lambda L,dx=660:[((x-dx)/S,y/S+150) for x,y in L]
def z(H,W,P,b):e=W/560;m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[(np.array(P)*e*16).round().astype(np.int32)],1,cv2.LINE_8,4);return cv2.GaussianBlur(m.astype(np.float32),(0,0),b)[...,None]
def mujer():
    f=carga('abdominales-con-rueda-arrodillado-mujer',5);e=f.shape[1]/560
    for c in u([(953,248),(1067,213)]):logo(f,(c[0]-9,c[1]-9,c[0]+9,c[1]+9),70)
    o0=f.copy();a=f[...,3].astype(float);Y,X=np.mgrid[:f.shape[0],:f.shape[1]]/e;f[...,3]=np.where(Y>505,np.clip((a-150)*2.6,0,255),np.clip((a-60)*1.4,0,255)).astype(np.uint8);f=mayor(f,90)
    D=np.hypot(X-466.6,Y-518);ci=np.clip((43.4-D)*e+.5,0,1);skn=(f[...,0].astype(int)-f[...,2]>40)&(D<75)
    # sombra del piso
    d=f[...,:3].astype(int);g=((d.max(2)-d.min(2)<22)&(d.mean(2)>70)&(((Y>526)&(X>105)&(X<420))|(Y>562)))
    f[...,3][cv2.dilate(g.astype(np.uint8),np.ones((3,3)))>0]=0;f=mayor(f,90)
    q=limpia(pre(f),2);sk=cv2.GaussianBlur(cv2.dilate(cv2.morphologyEx(skn.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3))),np.ones((3,3))).astype(np.float32),(0,0),.7)*(Y<540);Z=(D<62)
    an=np.arctan2(Y-518,X-466.6);tono=np.where(D>38.5,52-10*np.abs(D-41)+10*np.cos(an+2.2),30.);oq=pre(o0);ok=(D<38.5)[...,None];ru=np.dstack([np.where(ok,oq[...,:3],np.dstack([tono]*3)),np.full(D.shape,255.)])*ci[...,None]
    fu=q*sk[...,None]+0;r=ru*(1-sk[...,None])+q*sk[...,None];return np.where(Z[...,None],r,q).astype(np.float32)
def pose(c,x):
    """x 0 recogido, 1 extendido -> puntos P,Q"""
    R=lambda L,ce,g,d=(0,0):gira(L,ce,g,*d);cad,kn,ho,ru=[np.array(c[k],float) for k in('cad','kn','ho','ru')]
    gm=c['gm'][0]+(c['gm'][1]-c['gm'][0])*x;gt=c['gt'][0]+(c['gt'][1]-c['gt'][0])*x;dc=R([cad],kn,gm)[0]-cad
    h=R([ho],cad,gt,dc)[0];L=np.linalg.norm(ru-ho);s=np.clip((ru[1]-h[1])/L,-1,1);al=np.degrees(np.arcsin(s));a0=np.degrees(np.arctan2(ru[1]-ho[1],ru[0]-ho[0]));al=al if 1 else 0;gb=al-a0;R2=h+L*np.array([np.cos(np.radians(al)),s]);
    P=[];Q=[]
    def pon(p,q):P.extend([tuple(v) for v in p]);Q.extend([tuple(v) for v in q])
    pon(c['fijo'],c['fijo']);pon(c['mus'],R(c['mus'],kn,gm));pon(c['pel'],R(c['pel'],cad,gm*.4+gt*.45,dc));pon(c['tor'],R(c['tor'],cad,gt,dc))
    pon(c['cab'],R(c['cab'],c['cue'],c.get('gc',-.35)*(gt),*(R([c['cue']],cad,gt,dc)[0]-np.array(c['cue']))) if 0 else [q for q in gira(R(c['cab'],cad,gt,dc),R([c['cue']],cad,gt,dc)[0],c.get('gc',-.4)*gt)])
    pon(c['bra'],R(c['bra'],ho,gb,h-ho));w=R2-ru;pon(c['rue'],[np.array(p)+w for p in c['rue']]);return P,Q,gb,R2
CM=dict(cad=u([(925,240)])[0],kn=u([(940,440)])[0],ho=u([(1112,165)])[0],ru=u([(1210,436)])[0],gm=(-2,11),gt=(-3,20),
 fijo=u([(700,450),(770,350),(790,415),(840,435),(880,450),(940,452),(980,435),(880,385),(830,375)]),mus=u([(880,330),(965,330),(985,330),(890,380),(975,380)]),pel=u([(872,225),(905,190),(970,190),(985,265),(880,285),(950,290)]),
 tor=u([(1030,170),(1030,150),(1065,115),(1060,250),(1090,250),(1020,262)]),cue=u([(1140,125)])[0],cab=u([(1190,50),(1250,90),(1215,165),(1200,120),(1165,80),(1100,105)]),
 bra=u([(1100,220),(1155,205),(1115,290),(1170,285),(1150,350),(1190,345)]),rue=u([(1160,436),(1262,436),(1210,386),(1210,486),(1210,436),(1190,410)]))
if __name__=='__main__':
    q,foto=sys.argv[1],len(sys.argv)>2
    if q=='m':p,c=mujer(),CM;pos=(.80,8,55);mz=[u([(982,222),(1032,204),(1062,243),(1035,256),(990,265)])];nom='abdominales-con-rueda-arrodillado-mujer';ang=20
    else:from a3_166h import hombre;p,c,pos,mz=hombre();nom='abdominales-con-rueda-arrodillado';ang=20
    H,W=p.shape[:2];p=lienzo(p,*pos);k,ox,oy=pos;M=lambda L:[(x*k+ox,y*k+oy) for x,y in L];c={a:b if a=='he' else (M(b) if isinstance(b,list) else (M([b])[0] if a in('cad','kn','ho','ru','cue') else b)) for a,b in c.items()}
    he=lienzo(c.pop('he'),*pos) if 'he' in c else None
    m=pol(752,560,[M(mz[0])],5*k)*(p[...,3]/255);d=p[...,:3];m=m*cv2.GaussianBlur(((d[...,0]-d[...,2])>18).astype(np.float32),(0,0),1);fb=fibras((752,560),ang);n=108;o=[]
    for i in ([0,18,30,54] if foto else range(n)):
        x=ciclo(i,n,(0,0),(.45,1),(.56,1),(.96,0));x=x*.985+.0075+.0075*np.sin(6*np.pi*i/n);P,Q,gb,R2=pose(c,x)
        if he is not None:ix=[j for j,v in enumerate(P) if v in set(map(tuple,c['cab']))];hh=deforma(he,[P[j] for j in ix],[Q[j] for j in ix]);P,Q=[v for j,v in enumerate(P) if j not in ix],[v for j,v in enumerate(Q) if j not in ix]
        t=encender(p/255.,[(m,fb,.9)],.4+.6*x);t[...,:3]=np.minimum(t[...,:3],t[...,3:]);b=deforma((t*255).astype(np.float32),P,Q);o.append(b if he is None else sobre(b,hh))
        if i in(0,54):print(round(gb,1),R2)
    sale(o,len(o) if foto else n,nom,foto)
