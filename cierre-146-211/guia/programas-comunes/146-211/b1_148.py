"""148 curl inverso de biceps con barra. Base: el curl de biceps del banco (mismo cuerpo, barra y recorrido); las manos
supinas se cambian por punos pronos del mismo personaje (press militar de pie arriba, elevacion de talones sentado
abajo) y se enciende el antebrazo.  python3 b1_148.py h|m ver|todo"""
import sys,numpy as np,cv2
from PIL import Image
from a1_base import *
from scipy.interpolate import PchipInterpolator
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
def poli(P,b=.6):
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),b) if b else m
def limpia(f):
    f=orilla.orilla(f,2,8);f=f.copy();f[...,3]=np.clip((f[...,3].astype(np.float32)-105)*255/140,0,255).astype(np.uint8);return f
def g_(n,i):
    F=carga(n,[i]);return pre(limpia(F[0])).astype(np.float32)
#      puno izq (la barra pasa por aqui), codo izq, puno der, codo der
KM={0:[(194,369),(226,262),(328,372),(340,262)],4:[(190,367),(225,262),(328,372),(341,262)],8:[(183,325),(222,255),(315,328),(346,253)],
    12:[(170,250),(218,258),(303,249),(355,243)],16:[(176,184),(214,252),(303,178),(350,238)],20:[(188,150),(206,256),(308,139),(342,250)],24:[(190,142),(206,252),(309,129),(342,250)]}
CF=dict(h=dict(src='curl-biceps-con-barra',sal='curl-inverso-biceps-con-barra',K=KM,corte=14,
    # punos prestados: poligono, centro de la barra, direccion del antebrazo en la foto
    baja=('elevacion-de-talones-sentado',[(298,253),(303,252),(309,250.5),(316,250),(322,251),(328,253),(332,256),(334,261),(335.5,266),(335,271),(332,276),(328,279),(323,280.5),(318,281),(314,282.5),(309,282),(304,278),(302,276),(306,275),(311,276),(313,273),(312,268),(309,264),(303,263.5),(298,263)],(318,267),38.),
    alta=('press-militar-con-barra-de-pie',
       [(178,194),(176,187),(178,180),(182,175),(183,170),(190,168),(196,167),(202,168),(207,171),(209,178),(208,186),(204,192),(198,195),(190,196),(182,196)],(193,182),-88.,
       [(354,182),(356,175),(362,168),(370,168.5),(376,170),(384,173),(388,177),(390,184),(391,190),(388,194),(382,196),(372,196),(365,195),(360,193),(355,188)],(373,182),-98.),
    s_baja=1.12,s_alta=1.16,barra=(4.7,(49,47,49)),n=25,mitad=16,alcance=30,paso=(108,47,6)),
  m=dict(src='curl-biceps-con-barra-mujer',sal='curl-inverso-biceps-con-barra-mujer',corte=5,n=13,mitad=6,alcance=44,paso=(108,47,6),
    K={0:[(196,345),(222,248),(328,343),(336,248)],2:[(189,325),(222,250),(320,331),(345,245)],4:[(180,272),(224,252),(307,273),(348,242)],
       6:[(178,195),(226,240),(299,194),(346,238)],8:[(181,153),(218,246),(303,145),(345,240)],10:[(191,140),(210,250),(308,132),(345,243)],12:[(193,137),(208,250),(309,129),(345,244)]},
    baja=('elevacion-de-talones-sentado-mujer',[(310,270),(318,268.5),(327,269),(336,270),(343,273),(347,277),(349,282),(349,289),(347,294),(342,297.5),(336,299.5),(329,300),(325.5,297),(324.5,292),(325,286),(322.5,282),(317,280),(311,279),(308.5,275)],(329,284),28.),
    alta=('press-militar-con-barra-de-pie-mujer',
       [(183.7,186),(184.5,181),(187.5,176),(191,173),(199,171.7),(207,171),(214,170.7),(219,174),(220.7,179.5),(220,186),(215,187.5),(210,190),(207.5,194),(202.5,197),(197,197),(192,195),(189,193),(185,190)],(203,182),-95.,
       [(364,175),(366,172.5),(371,171),(377.5,172),(384,174),(390,177.5),(394,182.5),(397.5,190),(398,195),(393,198),(385,199),(379,197),(376,195),(369,193),(365,189),(362.5,182.5)],(377,183),-85.),
    s_baja=.98,s_alta=1.0,barra=(5.0,(52,48,49)),mira=(16,20,24,28,32),cierra=7,cierra_b=5,iguala=1,espejos=((True,True),(False,False))))
def piel(p,m=26):
    d=des(p).astype(int);return cv2.GaussianBlur(((d[...,0]-d[...,2]>m)&(d[...,0]>70)&(d[...,3]>150)).astype(np.float32),(0,0),.5)
def afin(b,ub,B,u,s,espejo):
    """lleva b->B y la direccion ub (grados) a u; espejo refleja sobre el eje del antebrazo"""
    def R(a):t=np.radians(a);return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    F=np.diag([1.,-1.]) if espejo else np.eye(2)
    A=R(u)@F@R(-ub)*s;return np.float32(np.c_[A,np.array(B,float)-A@np.array(b,float)])
class Figura:
    def __init__(s,c):
        C=CF[c];s.C=C;k=sorted(C['K']);A=np.array([C['K'][i] for i in k],float);s.f=PchipInterpolator(k,A)
        n,P,b,ub=C['baja'];p=g_(n,0)
        s.baja=(p*(poli(P,.6)*cv2.morphologyEx(piel(p,22),cv2.MORPH_CLOSE,np.ones((C.get('cierra_b',1),)*2)))[...,None],b,ub)
        n,P1,b1,u1,P2,b2,u2=C['alta'];p=g_(n,0)
        def lleno(t):return cv2.morphologyEx(piel(p,t),cv2.MORPH_CLOSE,np.ones((C.get('cierra',1),)*2))
        s.alta=[(p*(poli(P1,.6)*lleno(20))[...,None],b1,u1),(p*(poli(P2,.6)*lleno(20))[...,None],b2,u2)]
        F=carga(C['src']);s.F=[pre(limpia(F[i])).astype(np.float32) for i in range(C['n'])]
        def media(q,m=None):
            d=des(q).astype(np.float32);k=(d[...,3]>230)&(d[...,0]-d[...,2]>30)&(d[...,1]>50)
            if m is not None:k&=m
            return d[k][:,:3].mean(0)
        ref=media(s.F[0],(tubo(H,W,[C['K'][0][1],C['K'][0][0]],14)>.5)|(tubo(H,W,[C['K'][0][3],C['K'][0][2]],14)>.5))
        def igual(q):
            g=1+(ref/np.maximum(media(q),1)-1)*.8;d=des(q).astype(np.float32);d[...,:3]=np.clip(d[...,:3]*g,0,255);return pre(d.astype(np.uint8)).astype(np.float32)
        s.baja=(igual(s.baja[0]),)+s.baja[1:];s.alta=[(igual(q[0]),)+q[1:] for q in s.alta]
    def cuadro(s,i,lv):
        C=s.C;BL,EL,BR,ER=s.f(i);p=s.F[i].copy()
        dir_=(BR-BL)/np.linalg.norm(BR-BL);nb=np.array([-dir_[1],dir_[0]])
        brazos=[(BL,EL),(BR,ER)]
        # fuera la mano vieja: se repone lo que habia detras
        d0=des(p).astype(int)
        sk=((d0[...,0]-d0[...,2]>18)&(d0[...,0]>55)&(d0[...,3]>40)).astype(np.uint8)
        sk=cv2.morphologyEx(sk,cv2.MORPH_CLOSE,np.ones((5,5)))
        ks=(C['n']-1,0) if i<=C['mitad'] else (0,C['n']-1)
        if 'iguala' in C:ks=(C['n']-1,0) if i<=2 else (0,C['n']-1)
        def ocupado(k):                                   # donde esa placa tiene brazo
            bl,el,br,er=C['K'][k];return np.maximum(tubo(H,W,[el,bl],19),tubo(H,W,[er,br],19))
        o1,o2=ocupado(ks[0])[...,None],ocupado(ks[1])[...,None]
        fondo=s.F[ks[0]]*(1-o1)+s.F[ks[1]]*o1*(1-o2)
        for B,E in brazos:
            u=(B-E)/np.linalg.norm(B-E);t=(X-B[0])*u[0]+(Y-B[1])*u[1];r=np.hypot(X-B[0],Y-B[1])
            m=sk*((r<25)&(t>-9)).astype(np.uint8);m=cv2.GaussianBlur(cv2.dilate(m,np.ones((5,5))).astype(np.float32),(0,0),.7)[...,None]
            F_=fondo
            if C.get('iguala'):
                c_,f_=des(p).astype(np.float32),des(fondo).astype(np.float32)
                an=(r>20)&(r<40)&(piel(p,26)>.9)&(piel(fondo,26)>.9)
                if an.sum()>30:
                    g=np.clip(np.median(c_[an][:,:3],0)/np.maximum(np.median(f_[an][:,:3],0),1),.75,1.9)
                    f_[...,:3]=np.clip(f_[...,:3]*np.where(piel(fondo,26)[...,None]>.5,g,1.),0,255);F_=pre(f_.astype(np.uint8)).astype(np.float32)
            if 'iguala' in C:                              # sin el rojo de la placa prestada
                q_=des(F_).astype(np.float32);ro=np.clip((q_[...,0]-q_[...,1]-np.maximum(48,q_[...,0]*.36))/20,0,1)[...,None]
                q_[...,:3]=q_[...,:3]*(1-ro)+q_[...,0:1]*np.array([.86,.62,.49])*ro
                F_=pre(q_.clip(0,255).astype(np.uint8)).astype(np.float32)
            p=p*(1-m)+F_*m
        # la barra: recta medida en la foto a los lados de las manos, redibujada de mano a mano
        d1=des(s.F[i]).astype(int);osc=(d1[...,:3].max(-1)<85)&(d1[...,3]>150);m_=(BR[1]-BL[1])/(BR[0]-BL[0]);pts=[]
        for x0 in [BL[0]-k for k in C.get('mira',(28,32,36,40,44))]+[BR[0]+k for k in C.get('mira',(28,32,36,40,44))]+[BL[0]+k for k in (30,40,50)]:
            x=int(round(x0));ye=BL[1]+m_*(x-BL[0]);col=osc[int(ye)-18:int(ye)+19,x];y=0
            while y<len(col):
                if col[y]:
                    y1=y
                    while y1<len(col) and col[y1]:y1+=1
                    if 7<=y1-y<=14 and y>0 and y1<len(col):pts.append((x,int(ye)-18+(y+y1-1)/2,y1-y))
                    y=y1
                else:y+=1
        P=np.array(pts,float).reshape(-1,3);res=P[:,1]-(BL[1]+m_*(P[:,0]-BL[0]));ok=np.abs(res-(np.median(res) if len(res) else 0))<3
        if ok.sum()>=4 and np.ptp(P[ok,0])>60:q=np.polyfit(P[ok,0],P[ok,1],1)
        else:q=np.array([m_,BL[1]-m_*BL[0]+(np.median(res[ok]) if ok.any() else 0)])
        rb=float(np.clip(np.median(P[ok,2])/2,4.2,5.6)) if ok.any() else C['barra'][0]
        BL=np.array([BL[0],np.polyval(q,BL[0])]);BR=np.array([BR[0],np.polyval(q,BR[0])]);brazos=[(BL,EL),(BR,ER)]
        dir_=(BR-BL)/np.linalg.norm(BR-BL);nb=np.array([-dir_[1],dir_[0]])
        a=BL-dir_*30;b=BR+dir_*C['alcance'];tt=np.linspace(0,1,40)[:,None];L=a+(b-a)*tt
        z=tubo(H,W,L,rb);v=((X-BL[0])*nb[0]+(Y-BL[1])*nb[1])/rb
        col=np.array(C['barra'][1],float)*(1+.2*np.exp(-((v+.35)/.3)**2))[...,None]
        p=sobre(np.dstack([col*z[...,None],z*255]).astype(np.float32),p)
        # antebrazos en rojo (supinador largo y extensores)
        mu=np.zeros((H,W),np.float32)
        for k,(B,E) in enumerate(brazos):
            v=B-E;n=np.array([-v[1],v[0]])/np.linalg.norm(v);a=E+v*.12;b=E+v*.55
            mu=np.maximum(mu,tubo(H,W,[a,E+v*.30,b],[8,10.5,5],3.))
        mu=mu*cv2.GaussianBlur(piel(p,30),(0,0),.8)
        d=des(p).astype(np.float32);ya=np.clip((d[...,0]-d[...,1]-np.maximum(48,d[...,0]*.40))/28,0,1)
        v=B-E;p=(np.clip(encender((p/255.).astype(np.float32),[(mu*(1-.7*ya),fibras((H,W),100),.85)],lv),0,1)*255).astype(np.float32)
        # muneca: el propio antebrazo, corrido hasta el puno nuevo, para que no quede hueco
        for B,E in brazos:
            u=(B-E)/np.linalg.norm(B-E)
            wr=cv2.warpAffine(s.F[i],np.float32([[1,0,u[0]*13],[0,1,u[1]*13]]),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
            mw=tubo(H,W,[B-u*22,B-u*8],[9.5,8.5],.8)*cv2.GaussianBlur(piel(wr,28),(0,0),.6)
            if 'iguala' in C:                               # la muneca sin el rojo corrido del antebrazo
                q_=des(wr).astype(np.float32);ro=np.clip((q_[...,0]-q_[...,1]-np.maximum(48,q_[...,0]*.36))/20,0,1)[...,None]
                q_[...,:3]=q_[...,:3]*(1-ro)+q_[...,0:1]*np.array([.86,.62,.49])*ro
                wr=pre(q_.clip(0,255).astype(np.uint8)).astype(np.float32)
            p=sobre(wr*mw[...,None],p)
        # punos pronos
        for k,(B,E) in enumerate(brazos):
            u=np.degrees(np.arctan2(B[1]-E[1],B[0]-E[0]))
            if 'espejos' in C:pz,b,ub=s.baja;M=afin(b,ub,B,u,C['s_baja'],C['espejos'][int(i>C['corte'])][k])
            elif i<=C['corte']:pz,b,ub=s.baja;M=afin(b,ub,B,u,C['s_baja'],True)
            else:pz,b,ub=s.alta[k];M=afin(b,ub,B,u,C['s_alta'],False)
            t=np.clip(cv2.warpAffine(pz,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);t[...,:3]=np.minimum(t[...,:3],t[...,3:])
            v=(B-E)/np.linalg.norm(B-E);q=(X-B[0])*v[0]+(Y-B[1])*v[1];t=t*np.clip((q+19)/6,0,1)[...,None]
            p=sobre(t,p)
        return np.round(p).clip(0,255)
if __name__=='__main__':
    c=sys.argv[1];f=Figura(c)
    if sys.argv[2]=='ver':
        J=eval(sys.argv[3]) if len(sys.argv)>3 else [0,8,12,13,18,24]
        caja=(110,90,420,420);S=[]
        for i in J:
            x=Image.fromarray(des(f.cuadro(i,.34+.6*i/(f.C['n']-1)))).crop(caja);x=x.resize((930,990),1);q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);S.append(q.convert('RGB'))
        G=Image.new('RGB',(930*3,990*-(-len(S)//3)))
        for j,q in enumerate(S):G.paste(q,(j%3*930,j//3*990))
        G.save(f'v/b1_148{c}.jpg',quality=88)

M_=np.float32([[.95,0,9],[0,.95,16]])
def sale(z):
    """encaja la figura y le pone tapa a la manga que la foto traia cortada por el borde"""
    w=np.clip(cv2.warpAffine(z.astype(np.float32),M_,(W,H),flags=cv2.INTER_CUBIC),0,255);w[...,:3]=np.minimum(w[...,:3],w[...,3:])
    x=int(M_[0,0]*559+M_[0,2])-1;col=w[:,x,3]>120;y=np.where(col[:600])[0]
    if 8<len(y)<40:
        yc=(y[0]+y[-1])/2;ry=(y[-1]-y[0])/2+.5
        for rx_,ry_,c in ((5.,ry,(34,33,35)),(3.2,ry*.68,(72,70,73)),(1.8,ry*.36,(24,23,25))):
            m=np.zeros((H,W),np.float32);cv2.ellipse(m,(int((x+.5)*16),int(yc*16)),(int(rx_*16),int(ry_*16)),0,0,360,1.,-1,cv2.LINE_AA,4)
            w=sobre(np.dstack([np.array(c,np.float32)*m[...,None],m*255]),w)
    return des(np.round(w).clip(0,255))
def todo(c,f):
    import os,time
    T=time.time();P=[]
    for i in range(f.C['n']):
        r=f'v/b1_148{c}_{i:02d}.npy'
        if os.path.exists(r) and os.path.getmtime(r)>os.path.getmtime('b1_148.py'):P.append(np.load(r).astype(np.float32));continue
        z=f.cuadro(i,.36+.58*i/(f.C['n']-1));np.save(r,z.astype(np.uint8));P.append(z.astype(np.float32))
    m=[np.abs(P[i+1]-P[i]).mean() for i in range(len(P)-1)]
    S=Paso(P,par=np.r_[0,np.cumsum(np.array(m)+.15*np.mean(m))]);S.Q=4000
    S.d=S.d.replace('va1/k_','v/b1_k_');os.makedirs(S.d,exist_ok=True)
    PS=pasos(108,47,6);G=[]
    for j in range(108):
        z,y=S(PS[j]);G.append(orilla.orilla(sale(z),1))
        if time.time()-T>40:print('falta, repetir',j);return
    guardar(np.stack(G),[42,42,41]*36,'rD/'+f.C['sal']+'.webp',90)
    print('listo')
if __name__=='__main__' and sys.argv[2]=='todo':todo(c,f)
