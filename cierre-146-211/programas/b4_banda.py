# 146 curl con banda (hombre): igual que a1_banda, pero en el tramo medio el antebrazo pasa de una pose a otra poco a poco (no de golpe)
import pickle,sys,numpy as np,cv2
_a=sys.argv[1:];sys.argv=['x','h']
import a1_banda as A1
from a1_base import *
c,P,B,SU=pickle.load(open('/tmp/b4_banda2.pkl','rb'));c['q']='h';ix=c['ix'];H,W=752,560;Y,X=np.mgrid[:H,:W]
def pieza(q,k):
    ek,rk=('ed','rad') if k==4 else ('ei','rai')
    e=np.array(llave(c[ek],ix[q]));h=B[q][k];r=np.array(llave(c[rk],ix[q]))+1;u=(h-e)/np.hypot(*(h-e));Q=P[q]
    m=tubo(H,W,[e,h-u*14,h],[r[0]+1.5,r[1]+1,15.5],.8);m=np.maximum(m,tubo(H,W,[h+u*3],14.5,.8))
    pi=np.clip((Q[...,0]-Q[...,2]-20)/14,0,1)*(Q[...,3]/255);pi=cv2.morphologyEx(pi.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5)))
    return (Q*(m*pi)[...,None]).astype(np.float32),e,h
PZ={(q,k):pieza(q,k) for q in (4,5) for k in (2,4)}
def llevar(src,E,h_):
    L,e,h=src;u=(h-e)/np.hypot(*(h-e));d=np.arctan2(*(h_-E)[::-1])-np.arctan2(*(h-e)[::-1]);s=np.hypot(*(h_-E))/np.hypot(*(h-e))
    R=np.array([[np.cos(d),-np.sin(d)],[np.sin(d),np.cos(d)]])@(np.eye(2)+(s-1)*np.outer(u,u));M=np.c_[R,E-R@e].astype(np.float32)
    return np.clip(cv2.warpAffine(L,M,(W,H),flags=cv2.INTER_CUBIC),0,255)
def mezcla(a,b,w):
    if w<=.02:return a
    if w>=.98:return b
    d=(a[...,3]>3)|(b[...,3]>3);ys,xs=np.nonzero(d);y0,y1,x0,x1=max(0,ys.min()-24),min(H,ys.max()+24),max(0,xs.min()-24),min(W,xs.max()+24)
    y1=y0+(y1-y0+31)//32*32;x1=x0+(x1-x0+31)//32*32;o=a.copy();o[y0:y1,x0:x1]=medio(a[y0:y1,x0:x1].copy(),b[y0:y1,x0:x1].copy(),w);return o
def brazos(p,y):
    j=min(int(y),len(P)-2);t=y-j
    to=np.zeros((H,W),np.uint8);cv2.fillPoly(to,[np.array(c['torso'],np.int32)],255);to=cv2.erode(to,np.ones((7,7)));to[:,:240]=0;to[:,308:]=0;to=cv2.GaussianBlur(to.astype(np.float32)/255*np.clip((Y-203)/8,0,1)*np.clip((345-Y)/15,0,1),(0,0),1.5)[...,None];p=p*(1-to)+SU*to
    w=float(np.clip((y-4.06)/(4.94-4.06),0,1))
    for k,ek,rk,hx in((4,'ed','rad',333),(2,'ei','rai',207)):
        e=[np.array(llave(c[ek],ix[q])) for q in(j,j+1)];h=[B[q][k] for q in(j,j+1)];r=[np.array(llave(c[rk],ix[q]))+1 for q in(j,j+1)]
        E=e[0]*(1-t)+e[1]*t;a=[np.arctan2(*(h[q]-e[q])[::-1]) for q in(0,1)];l=[np.hypot(*(h[q]-e[q])) for q in(0,1)];an=a[0]*(1-t)+a[1]*t;h_=E+(l[0]*(1-t)+l[1]*t)*np.array([np.cos(an),np.sin(an)])
        z=np.zeros((H,W),np.float32)
        for s_ in np.linspace(-.08,1.08,6):
            g=h[0]*(1-s_)+h[1]*s_;u=(g-E)/np.hypot(*(g-E));z=np.maximum(z,tubo(H,W,[E+u*6,g+u*5],[r[0][0]+7,max(r[0][1],16)+7]))
        z=z*(1-tubo(H,W,[(hx,150),E],[27,r[0][0]+.5] if k==2 else [15,r[0][0]+.5]));z=cv2.GaussianBlur(z,(0,0),1.)[...,None];antes=p;p=p*(1-z)+SU*z
        Z=mezcla(llevar(PZ[(4,k)],E,h_),llevar(PZ[(5,k)],E,h_),w)
        p=sobre(Z,p)
        if k==2:
            # pliegue del codo: donde quedaba un hueco oscuro vuelve la piel del mismo cuadro
            disco=tubo(H,W,[(206,233)],11,1.5);osc=((p[...,:3].max(-1)<95)|(p[...,3]<200)).astype(np.float32)
            f=des(p);g=cv2.inpaint(f[...,:3].copy(),(cv2.dilate((osc*(disco>.3)).astype(np.uint8),np.ones((3,3)))).astype(np.uint8),4,cv2.INPAINT_TELEA)
            m=cv2.GaussianBlur(cv2.dilate((osc*disco).astype(np.float32),np.ones((3,3))),(0,0),.8)*disco;m=m[...,None]
            f[...,:3]=(f[...,:3]*(1-m)+g*m).round();f[...,3]=np.maximum(f[...,3],(m[...,0]*255)).astype(np.uint8);p=pre(f).astype(np.float32)
        c['_m'][k]=h_
    return p
n=108;D=np.array([sum(np.hypot(*(B[j+1][k]-B[j][k])) for k in (2,4))/2 for j in range(len(P)-1)]);D=D+.12*D.mean()
S=Paso(P,54,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(n)
def cuadro(i):
    x=PS[i];p,y=S(x);c['_m']={};b=llave({k:B[k] for k in range(len(B))},y)
    if 4.02<y<4.98:p=brazos(p,y);b=A1.mueve(b,c)
    else:p=A1.punos(p,P,B,y,c)
    p=A1.rojo('h',p,b,c,x);return des(A1.banda('h',p,b,c,i*.7))
if __name__=='__main__':
    import os,orilla,time
    if _a and _a[0]=='foto':
        L=[int(v) for v in _a[1:]];ver([orilla.orilla(cuadro(i)) for i in L],'v/b4_bf.png',min(5,len(L)),2.2,0,caja=(150,90,440,380),fondo=(150,200,150));sys.exit()
    os.makedirs('/tmp/b4_bc',exist_ok=True);t0=time.time()
    for i in range(108):
        if not os.path.exists(f'/tmp/b4_bc/{i}.npy'):
            np.save(f'/tmp/b4_bc/{i}.npy',orilla.orilla(cuadro(i)))
            if time.time()-t0>45:break
    print(len(os.listdir('/tmp/b4_bc')))
