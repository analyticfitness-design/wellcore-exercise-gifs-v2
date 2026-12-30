"""148 mujer: cuerpo interpolado SIN barra ni punos; barra y punos se ponen despues en cada cuadro (quedan nitidos).
python3 b1_148f.py ver|todo"""
import sys,os,time,numpy as np,cv2
ARG=sys.argv[1:];sys.argv=['x','m','no']
exec(open('/home/user/w/b1_148.py').read())
from scipy.interpolate import PchipInterpolator
C=f.C;N=C['n']
def sinrojo(q):
    d=des(q).astype(np.float32);ro=np.clip((d[...,0]-d[...,1]-np.maximum(48,d[...,0]*.36))/20,0,1)[...,None]
    d[...,:3]=d[...,:3]*(1-ro)+d[...,0:1]*np.array([.86,.62,.49])*ro
    return pre(d.clip(0,255).astype(np.uint8)).astype(np.float32)
def base(i,lv):
    BL,EL,BR,ER=f.f(i);p=f.F[i].copy()
    d0=des(p).astype(int);sk=((d0[...,0]-d0[...,2]>18)&(d0[...,0]>55)&(d0[...,3]>40)).astype(np.uint8);sk=cv2.morphologyEx(sk,cv2.MORPH_CLOSE,np.ones((5,5)))
    ks=(N-1,0) if i<=2 else (0,N-1)
    def ocupado(k):
        bl,el,br,er=C['K'][k];return np.maximum(tubo(H,W,[el,bl],19),tubo(H,W,[er,br],19))
    o1,o2=ocupado(ks[0])[...,None],ocupado(ks[1])[...,None];fondo=f.F[ks[0]]*(1-o1)+f.F[ks[1]]*o1*(1-o2)
    for B,E in ((BL,EL),(BR,ER)):
        u=(B-E)/np.linalg.norm(B-E);t=(X-B[0])*u[0]+(Y-B[1])*u[1];r=np.hypot(X-B[0],Y-B[1])
        m=sk*((r<25)&(t>-9)).astype(np.uint8);m=cv2.GaussianBlur(cv2.dilate(m,np.ones((5,5))).astype(np.float32),(0,0),.7)[...,None]
        c_,f_=des(p).astype(np.float32),des(fondo).astype(np.float32);an=(r>20)&(r<40)&(piel(p,26)>.9)&(piel(fondo,26)>.9);F_=fondo
        if an.sum()>30:
            g=np.clip(np.median(c_[an][:,:3],0)/np.maximum(np.median(f_[an][:,:3],0),1),.75,1.9)
            f_[...,:3]=np.clip(f_[...,:3]*np.where(piel(fondo,26)[...,None]>.5,g,1.),0,255);F_=pre(f_.astype(np.uint8)).astype(np.float32)
        p=p*(1-m)+sinrojo(F_)*m
    # la barra de la foto: se mide y se borra entre las manos
    d1=des(f.F[i]).astype(int);osc=(d1[...,:3].max(-1)<85)&(d1[...,3]>150);m_=(BR[1]-BL[1])/(BR[0]-BL[0]);pts=[]
    for x0 in [BL[0]-k for k in C['mira']]+[BR[0]+k for k in C['mira']]+[BL[0]+k for k in (30,40,50)]:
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
    yl,yr=np.polyval(q,BL[0]),np.polyval(q,BR[0])
    a=np.array([BL[0],yl]);b=np.array([BR[0],yr]);di=(b-a)/np.linalg.norm(b-a);L=a-di*24+((b+di*(C['alcance']-8))-(a-di*24))*np.linspace(0,1,40)[:,None]
    d=np.round(des(p)).astype(np.uint8)
    dk=((d[...,:3].max(-1)<105)|(d[...,3]<250)).astype(np.uint8);dk=cv2.dilate(dk,np.ones((3,3)))
    mb=(tubo(H,W,L,7.5)>.3).astype(np.uint8)*dk
    rgb=cv2.inpaint(d[...,:3].copy(),((mb>0)|((d[...,3]<60)&(cv2.dilate(mb,np.ones((11,11)))>0))).astype(np.uint8),5,cv2.INPAINT_TELEA)
    al=cv2.inpaint(d[...,3].copy(),mb,5,cv2.INPAINT_TELEA)
    d=np.dstack([np.where(mb[...,None]>0,rgb,d[...,:3]),np.where(mb>0,al,d[...,3])]).astype(np.uint8);p=pre(d).astype(np.float32)
    # antebrazos en rojo
    mu=np.zeros((H,W),np.float32)
    for B,E in ((BL,EL),(BR,ER)):
        v=B-E;mu=np.maximum(mu,tubo(H,W,[E+v*.12,E+v*.30,E+v*.55],[8,10.5,5],3.))
    mu=mu*cv2.GaussianBlur(piel(p,30),(0,0),.8)
    d=des(p).astype(np.float32);ya=np.clip((d[...,0]-d[...,1]-np.maximum(48,d[...,0]*.40))/28,0,1)
    p=(np.clip(encender((p/255.).astype(np.float32),[(mu*(1-.7*ya),fibras((H,W),100),.85)],lv),0,1)*255).astype(np.float32)
    return p,(yl,yr)
def pone(p,y,YL,YR):
    BL,EL,BR,ER=f.f(y);BL=np.array([BL[0],YL(y)]);BR=np.array([BR[0],YR(y)])
    dir_=(BR-BL)/np.linalg.norm(BR-BL);nb=np.array([-dir_[1],dir_[0]]);rb=5.6
    a=BL-dir_*34;b=BR+dir_*C['alcance'];L=a+(b-a)*np.linspace(0,1,40)[:,None]
    z=tubo(H,W,L,rb);v=((X-BL[0])*nb[0]+(Y-BL[1])*nb[1])/rb
    col=np.array(C['barra'][1],float)*(1+.2*np.exp(-((v+.35)/.3)**2))[...,None]
    z0=p;p=sobre(np.dstack([col*z[...,None],z*255]).astype(np.float32),p)
    w1=float(y>4.9)                      # cambio de cara del puno con el antebrazo de frente
    for k,(B,E) in enumerate(((BL,EL),(BR,ER))):
        u=(B-E)/np.linalg.norm(B-E)
        wr=sinrojo(np.clip(cv2.warpAffine(z0,np.float32([[1,0,u[0]*13],[0,1,u[1]*13]]),(W,H),flags=cv2.INTER_CUBIC),0,255))
        mw=tubo(H,W,[B-u*19,B-u*8],[7.5,7.5],.9)*cv2.GaussianBlur(piel(wr,28),(0,0),.6)*float(np.clip((np.linalg.norm(B-E)-58)/22,0,1))
        p=sobre(wr*mw[...,None],p)
    for k,(B,E) in enumerate(((BL,EL),(BR,ER))):
        ang=np.degrees(np.arctan2(B[1]-E[1],B[0]-E[0]));pz,pb,ub=f.baja;v=(B-E)/np.linalg.norm(B-E);q=(X-B[0])*v[0]+(Y-B[1])*v[1]
        T=0
        for w,cara in ((1-w1,0),(w1,1)):
            if w<=0:continue
            M=afin(pb,ub,B,ang,C['s_baja'],C['espejos'][cara][k])
            t=np.clip(cv2.warpAffine(pz,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);t[...,:3]=np.minimum(t[...,:3],t[...,3:]);T=T+t*w
        p=sobre(T*np.clip((q+19)/6,0,1)[...,None],p)
    return np.round(p).clip(0,255)
T0=time.time()
B_=[base(i,.36+.58*i/(N-1)) for i in range(N)]
P=[np.round(b[0]).clip(0,255).astype(np.float32) for b in B_]
YL=PchipInterpolator(np.arange(N),[b[1][0] for b in B_]);YR=PchipInterpolator(np.arange(N),[b[1][1] for b in B_])
if ARG[0]=='ver':
    J=eval(ARG[1]);G=[]
    for i in J:
        x=Image.fromarray(des(pone(P[int(i)],i,YL,YR) if len(ARG)<3 else P[int(i)])).crop((100,80,420,400)).resize((640,640),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);G.append(q.convert('RGB'))
    S=Image.new('RGB',(640*min(3,len(G)),640*-(-len(G)//3)))
    for j,q in enumerate(G):S.paste(q,(j%3*640,j//3*640))
    S.save('v/b1_148f.jpg',quality=90)
else:
    m=[np.abs(P[i+1]-P[i]).mean() for i in range(N-1)]
    S=Paso(P,par=np.r_[0,np.cumsum(np.array(m)+.15*np.mean(m))]);S.Q=4000;S.d=S.d.replace('va1/k_','v/b1_k_');os.makedirs(S.d,exist_ok=True)
    PS=pasos(108,47,6);G=[]
    for j in range(108):
        z,y=S(PS[j]);r=f'{S.d}/a3_{int(round(y*1000))}.npy'
        if os.path.exists(r):a=np.load(r)
        else:a=pone(z,y,YL,YR).astype(np.uint8);np.save(r,a)
        G.append(orilla.orilla(sale(a.astype(np.float32)),1))
        if time.time()-T0>42:print('falta, repetir',j);sys.exit()
    guardar(np.stack(G),[42,42,41]*36,'rD/'+C['sal']+'.webp',90);print('listo')
