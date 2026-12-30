"""173 bird-dog mujer: patada en cuadrupedia (pierna) con la canilla en línea, y el brazo lejano extendido al frente.
python3 b3_bird.py claves|rife K|foto|render"""
import sys,numpy as np,cv2
from reparar import leer,guardar
from pose import *
import orilla
from b3_acostado import poli,hueso,rota,sobre
H,W=752,560
Y,X=np.mgrid[:H,:W].astype(np.float32)
S='patada-de-gluteo-en-cuadrupedia-mujer'
R={16:([(436,430),(475,387),(510,345),(512,285),(575,285),(575,385),(522,385),(495,425),(470,474)],(452,461,23),(449,465)),
   24:([(452,358),(463,320),(472,260),(465,170),(562,170),(562,265),(515,265),(513,330),(510,375),(495,385),(478,375)],(482,387,21),(480,390)),
   32:([(448,318),(440,290),(436,200),(415,95),(550,95),(550,190),(492,200),(495,260),(508,330),(506,348),(480,342)],(486,347,20),(484,348)),
   40:([(452,318),(440,290),(434,200),(400,145),(405,90),(550,90),(550,190),(492,200),(495,262),(506,320),(504,336),(470,330)],(481,340,21),(480,338))}
T=np.array([[.66,0,88],[0,.66,110],[0,0,1.]])
def A(M):return np.vstack([M,[0,0,1]])
def mv(dx,dy):return np.array([[1,0,dx],[0,1,dy],[0,0,1.]])
def gi(c,g):return A(cv2.getRotationMatrix2D((float(c[0]),float(c[1])),float(g),1.0))
def wp(p,M):
    q=cv2.GaussianBlur(p,(0,0),.4)
    return cv2.warpAffine(q,(T@M)[:2].astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
I=np.eye(3)
def puente(p,A_,K,B_,da,db):
    """p RGBA premultiplicada 560x752. Rehace la rodilla: tubo liso desde el muslo (antes de K) hasta la canilla (después)."""
    A_,K,B_=[np.array(v,float) for v in(A_,K,B_)];ua=(K-A_)/np.linalg.norm(K-A_);ub=(B_-K)/np.linalg.norm(B_-K)
    P0=K-ua*da;P2=K+ub*db
    def muestra(pts):
        x=pts[...,0].astype(np.float32);y=pts[...,1].astype(np.float32);return cv2.remap(p,np.atleast_2d(x),np.atleast_2d(y),cv2.INTER_LINEAR)
    nv=lambda u:np.array((-u[1],u[0]))
    def ancho(P,u):
        sv=np.arange(-34,34.5,.5);a=muestra(P+nv(u)*sv[:,None])[:,0,3] if False else muestra((P+nv(u)*sv[:,None])[None])[0][:,3]>128
        idx=np.where(a)[0];grupos=np.split(idx,np.where(np.diff(idx)>2)[0]+1);g=min(grupos,key=lambda g_:np.abs(sv[g_]).min());return sv[g[0]],sv[g[-1]]
    a0,a1=ancho(P0,ua);b0,b1=ancho(P2,ub)
    k=4;big=np.zeros((H*k,W*k,4),np.float32);hecho=np.zeros((H*k,W*k),np.uint8)
    L=da+db;nt=int(L*k*2.2);t=np.linspace(0,1,nt)[:,None];v=np.linspace(-.04,1.04,240)
    C=(1-t)**2*P0+2*t*(1-t)*K+t**2*P2;D=2*(1-t)*(K-P0)+2*t*(P2-K);D/=np.linalg.norm(D,axis=1,keepdims=True);N=np.stack([-D[:,1],D[:,0]],1)
    s_=t[:,0]*t[:,0]*(3-2*t[:,0]);lo=a0*(1-s_)+b0*s_;hi=a1*(1-s_)+b1*s_
    lo=lo-1.0*np.sin(np.pi*t[:,0]);hi=hi+.5*np.sin(np.pi*t[:,0])
    pos=C[:,None]+N[:,None]*(lo[:,None]+(hi-lo)[:,None]*v[None])[...,None]
    da_=(t[:,0]*L);db_=((1-t[:,0])*L)
    ca=muestra((P0-ua*np.minimum(da_,30)[:,None,None]+nv(ua)*(a0+(a1-a0)*v)[None,:,None]));cb=muestra((P2+ub*np.minimum(db_,30)[:,None,None]+nv(ub)*(b0+(b1-b0)*v)[None,:,None]))
    w=np.clip((t[:,0]-.15)/.7,0,1);w=(w*w*(3-2*w))[:,None,None];col=ca*(1-w)+cb*w
    rgb_=col[...,:3]*255/np.maximum(col[...,3:],30)
    va=muestra((P0+nv(ua)*(a0+(a1-a0)*v)[:,None])[None])[0][:,3];vb=muestra((P2+nv(ub)*(b0+(b1-b0)*v)[:,None])[None])[0][:,3]
    al=va[None,:,None]*(1-w)+vb[None,:,None]*w;col=np.dstack([np.minimum(rgb_,255)*al/255,al]).astype(np.float32)
    ix=np.clip(np.round(pos[...,0]*k).astype(int),0,W*k-1);iy=np.clip(np.round(pos[...,1]*k).astype(int),0,H*k-1)
    big[iy,ix]=col;hecho[iy,ix]=1
    cerr=cv2.morphologyEx(hecho,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8));falta=((cerr>0)&(hecho==0))
    if falta.any():big=np.where(falta[...,None],cv2.GaussianBlur(big,(0,0),2)/np.maximum(cv2.GaussianBlur(hecho.astype(np.float32),(0,0),2),.05)[...,None],big).astype(np.float32)
    tubo=cv2.resize(big,(W,H),interpolation=cv2.INTER_AREA)
    # borrar lo viejo en la franja y poner el tubo, fundido en las puntas
    zona=np.zeros((H,W),np.uint8);i0,i1=int(nt*.05),int(nt*.95)
    ext=C[i0:i1,None]+N[i0:i1,None]*np.linspace(-27,27,200)[None,:,None]
    zona[np.clip(np.round(ext[...,1]).astype(int),0,H-1),np.clip(np.round(ext[...,0]).astype(int),0,W-1)]=1
    zona=cv2.morphologyEx(zona,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));z=cv2.GaussianBlur(zona.astype(np.float32),(0,0),.7)[...,None]
    base=p*(1-z)
    return (base+tubo*z).clip(0,255).astype(np.float32)
def claves():
    F,_=leer(f'g/{S}.webp');p40=pre(F[40])
    P=R[40][0][:-1]+[(504,336),(500,352),(482,361),(466,348),(454,322)]
    can=p40*poli(H,W,P,.6)[...,None]
    L=[];tf=lambda q:(T@np.array((q[0],q[1],1.)))[:2]
    K={12:(403,507,39),16:(449,465,51),20:(479,435,73),24:(480,390,82),28:(487,368,93),32:(484,348,98),36:(482,342,99),40:(480,338,100)}
    P40=np.array(R[40][0],float);lej=wp(pre(F[40])*poli(H,W,[(315,452),(560,452),(560,560),(315,560)],.6)[...,None],I)
    for k in(0,8,12,16,20,24,28,32,36,40):
        p=pre(F[k])
        if k in K:
            kx,ky,an=K[k];M=cv2.getRotationMatrix2D((480.,338.),-(100-an),1.0);Q=P40@M[:,:2].T+M[:,2]+(kx-480,ky-338)
            m=cv2.dilate(poli(H,W,Q,0),np.ones((9,9)));m=cv2.GaussianBlur(m,(0,0),.7)*(1-poli(H,W,[],.6,[(kx+1,ky,22)]))
            p=p*(1-m)[...,None]
            n_,l,st,_=cv2.connectedComponentsWithStats((p[...,3]>40).astype(np.uint8));big=1+np.argmax(st[1:,4])
            p=p*(cv2.dilate((l==big).astype(np.uint8),np.ones((3,3)))>0)[...,None]
            p=sobre(wp(can,mv(kx-480,ky-336)@gi((480,338),-101)),wp(p,I))
            K_=tf((kx-4,ky));p=puente(p,tf((320,335)),K_,K_+(100,0),27,38)
            p=sobre(p,lej)
        else:p=wp(p,I)
        L.append(p.clip(0,255).astype(np.uint8))
    np.save('v/b3_bird_k.npy',np.stack(L))
def rife(j):
    from a3_vfi import medio
    L=np.load('v/b3_bird_k.npy').astype(np.float32)
    np.save(f'v/b3_bird_{j}.npy',np.stack([medio(L[j],L[j+1],.5)]).clip(0,255).astype(np.uint8))
def figura():
    L=np.load('v/b3_bird_k.npy');o=[]
    for j in range(len(L)-1):o+=[L[j]]+list(np.load(f'v/b3_bird_{j}.npy'))
    return o+[L[-1]]
NEAR=[(142,310),(158,294),(178,290),(194,305),(197,335),(192,380),(190,420),(190,445),(182,490),(177,530),(175,548),(160,556),(125,559),(86,556),(87,546),(108,544),(130,536),(149,533),(154,522),(156.5,505),(154,485),(154,455),(156,430),(155.5,385),(152.5,360),(145,338),(141.5,318)]
LEJ=[(70,505),(112,500),(120,470),(122,400),(122,340),(128,318),(146,312),(168,360),(168,537),(150,541),(135,539),(100,542),(70,540)]
MANO=[(154,522),(176,524),(176,548),(160,557),(125,560),(86,557),(87,546),(108,543),(130,536),(148,533)]
def go(foto=False):
    F,_=leer(f'g/{S}.webp');p0=pre(F[0]);G=figura();n=120;o=[]
    near=p0*poli(H,W,NEAR,.6)[...,None]
    quita=poli(H,W,LEJ,.6)*(1-poli(H,W,NEAR,.6))
    mano=near*poli(H,W,MANO,.5)[...,None]
    brazo=near*(1-poli(H,W,MANO,0)*np.clip((Y-530)/3,0,1))[...,None]*np.clip((541-Y)/3,0,1)[...,None]
    sh=(166,318);wr=np.array((164,537.))
    mus=[(214,322),(245,330),(284,336),(292,352),(286,372),(262,381),(232,388),(218,372),(224,345)]
    fb=fibras((H,W),12,fino=1.6,largo=24)
    for i in ([0,30,66] if foto else range(n)):
        d=ciclo(i,n,(0,0),(.06,0),(.40,1),(.70,1),(.96,0))
        u=d*(len(G)-1);a=min(int(u),len(G)-2);f=u-a
        if f<.03:g=G[a].astype(np.float32)
        elif f>.97:g=G[a+1].astype(np.float32)
        else:
            from fluir import entre2
            g=entre2(des(G[a].astype(np.float32)),des(G[a+1].astype(np.float32)),f,{})
        base=g*(1-wp(np.dstack([quita]*4).astype(np.float32)*255,I)[...,3]/255)[...,None]
        ang=-93*d
        b=wp(brazo,mv(-4*d,-4*d)@gi(sh,ang));b[...,:3]*=(1-.2*d)
        w2=gi(sh,ang)@np.array((wr[0],wr[1],1.))+(-4*d,-4*d,0)
        h=wp(mano,mv(w2[0]-wr[0],w2[1]-wr[1])@gi(wr,-8*d));h[...,:3]*=(1-.2*d)
        r=sobre(base,sobre(h,b))
        mm=wp((np.dstack([poli(H,W,mus,5)*(1-poli(H,W,NEAR,2))]*4)*255).astype(np.float32),I)[...,3]/255
        tx=encender(r/255.,[(mm,fb,.85)],.32+.63*d)
        tx[...,:3]=np.minimum(tx[...,:3],tx[...,3:]);o.append((tx*255).astype(np.float32))
    def limpia(x):
        a=np.clip((x[...,3]-50)*255/195,0,255);return x*np.where(x[...,3]>0,a/np.maximum(x[...,3],1),0)[...,None]
    o=[orilla.orilla(des(limpia(x))) for x in o]
    guardar(np.stack(o),80 if foto else [42,42,41]*(n//3),('v/b3_f_' if foto else 'rF/')+'bird-dog-mujer.webp',90)
if __name__=='__main__':
    a=sys.argv[1]
    if a=='claves':claves()
    elif a=='rife':rife(int(sys.argv[2]))
    else:go(a=='foto')
