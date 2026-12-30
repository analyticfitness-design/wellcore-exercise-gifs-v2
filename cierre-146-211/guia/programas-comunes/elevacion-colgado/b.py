from mez import mezcla
import sys,numpy as np,cv2;sys.path.insert(0,'/home/user/wellcore-laravel/scripts/ejercicios/animar')
from reparar import leer;from logo import quitar_en;from musculo import mascara,fibras,encender;from PIL import Image
from concurrent.futures import ThreadPoolExecutor
F,D=leer('/root/w/aud/g/toes-to-bar.webp');K=16
F,PL=quitar_en(list(F[:K]),[(0,275,289)]);print(sorted(PL))
F0=F[0].copy();X0,X1=78,398   # postes
def pm(f): f=f.astype(np.float32)/255;f[...,:3]*=f[...,3:];return f
def persona(f):
    s=f[...,:3].astype(int);cl=((s.max(-1)>105)|(s[...,0]-s[...,2]>28))&(f[...,3]>90);m=np.ones(f.shape[:2],np.float32);m[:,:X0]=0
    z=np.zeros_like(cl);z[150:,X1-30:]=cl[150:,X1-30:];z=cv2.morphologyEx(z.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15)))
    n,l,st,_=cv2.connectedComponentsWithStats(z);z=np.isin(l,[i for i in range(1,n) if st[i,4]>250]).astype(np.float32);z=cv2.GaussianBlur(z,(0,0),.8);m[:,X1:]=z[:,X1:]
    n,l,st,_=cv2.connectedComponentsWithStats(((f[...,3]*m)>90).astype(np.uint8));b=1+np.argmax(st[1:,4]);m*=cv2.dilate((l==b).astype(np.uint8),np.ones((5,5)));return pm(f)*m[...,None]
P=[persona(f) for f in F]
# sombra bajo los tenis del primer cuadro
y=np.arange(752)[:,None];s=F[0][...,:3].astype(int).max(-1);x=np.arange(560)[None];sue=np.interp(x,[225,262,272,281,299,312,319,330,345,355,366,380],[700,721,730,734.5,737,736,734,727,728.5,728,723,700]);P[0]=P[0]*np.clip(sue-y+.5,0,1)[...,None].astype(np.float32)
R=pm(F0);R[:,X0:X1-12]=0;R[:,X1-12:X1]*=1.;R[150:,:][:,X1-12:X1-1]*=(F0[150:,X1-12:X1-1,:3].max(-1)<70)[...,None]
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);dis.setFinestScale(0)
gr=lambda X:(cv2.cvtColor(X[...,:3].copy(),cv2.COLOR_RGB2GRAY)*190+(1-X[...,3])*255).clip(0,255).astype(np.uint8)
FL=[(dis.calc(gr(P[i]),gr(P[i+1]),None),dis.calc(gr(P[i+1]),gr(P[i]),None)) for i in range(K-1)];yy,xx=np.mgrid[0:752,0:560].astype(np.float32)
AB=[(214,330),(250,322),(287,334),(290,372),(284,412),(248,424),(206,414),(200,372)];M=mascara((752,560),AB,9);FB=fibras((752,560),88)
MS=[M]
for i in range(K-1):
    b=cv2.GaussianBlur(FL[i][1],(0,0),4);MS.append(cv2.remap(MS[-1],xx+b[...,0],yy+b[...,1],1))
def cuadro(u,n):
    i=int(min(np.floor(u),K-2));w=float(u-i);A,B=P[i],P[i+1];a,b=FL[i]
    if w<.01:o=A
    elif w>.99:o=B
    else:
        # el flujo se lleva al instante intermedio (dos pasos) para que el pie no se desdoble
        def va(I,fl,t):
            m=fl.copy()
            for _ in range(3): m=cv2.remap(fl,xx-t*m[...,0],yy-t*m[...,1],1)
            return cv2.remap(I,xx-t*m[...,0],yy-t*m[...,1],1)
        o=mezcla(va(A,a,w),va(B,b,1-w),w,VEL[i])
    m=MS[i]*(1-w)+MS[min(i+1,K-1)]*w;s=o[...,0]-o[...,2];m=m*(1-cv2.GaussianBlur((s>.12).astype(np.float32),(0,0),1.2))
    if n>.02:
        k_=(np.clip(m*3,0,1)*float(n))[...,None];o=o*(1-k_)+cv2.GaussianBlur(o,(0,0),2.2)*k_;o[...,3]=np.maximum(o[...,3],0);o=encender(o.astype(np.float32),[(m,FB,.85)],float(n))
    C=R*(1-o[...,3:])+o;return C
def u8(C):
    a=C[...,3:].clip(0,1);r=np.where(a>1e-4,C[...,:3]/np.maximum(a,1e-4),0).clip(0,1);return (np.concatenate([r,((a-.05)/.95).clip(0,1)],-1)*255+.5).astype(np.uint8)
def ang(p):
    c=p[...,:3]/np.maximum(p[...,3:],1e-3);m=(p[...,3]>.8)&(c.min(-1)>.5)&(c[...,0]-c[...,2]<.14)&(np.mgrid[0:752,0:560][0]>150);m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)));yy_,xx_=np.nonzero(m);return np.degrees(np.arctan2(xx_.mean()-240,yy_.mean()-440))
AG=np.maximum.accumulate([ang(p) for p in P])+np.arange(K)*1e-3;print(np.round(AG,1).tolist())
VEL=[float(np.clip((np.percentile(np.hypot(*np.moveaxis(f[0],-1,0))[(P if "P" in globals() and "C" not in globals() else C)[i][...,3]>.5],97)-22)/14,0,1)) for i,f in enumerate(FL)];print(np.round(VEL,1))
UD=lambda q:float(np.interp(AG[0]+q*(AG[-1]-AG[0]),AG,range(K)))
s=lambda x:.5-.5*np.cos(np.pi*x)
Q=[s(x) for x in np.concatenate([np.linspace(0,1,34,endpoint=False),np.ones(7),np.linspace(1,0,46,endpoint=False),np.zeros(9)])]
if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as X:O=np.stack(list(X.map(lambda q:u8(cuadro(min(UD(q),K-1.001),np.clip((q-.15)/.6,0,1))),Q)))
    np.save('ho.npy',O);S=Image.new('RGB',(6*400,2*537),'white')
    for i,f in enumerate((0,6,9,12,15,17,19,21,24,28,36,60)):
        im=Image.fromarray(O[f]).resize((400,537),3);S.paste(im,(i%6*400,i//6*537),im)
    S.save('b.png');d=np.abs(np.diff(np.concatenate([O,O[:1]]).astype(int),axis=0)).mean((1,2,3));print(np.round(d,2).tolist())
