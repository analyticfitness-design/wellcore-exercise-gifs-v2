"""patada de triceps (hombre): brazo pegado al tronco y quieto; solo se mueve el antebrazo (90 -> extendido).
python3 b4_ph_r.py ver r1,r2,.. | todo"""
import sys,os
from b4_ph import *
from PIL import Image
from musculo import fibras,encender
G,L=prep()
F0=fin(np.load('/tmp/b4_ph_c20.npy').astype(np.float32),L)
k=np.clip((F0[...,3]-100)/110,0,1);k=np.where(Y>240,k,1);F0=(F0*k[...,None]).astype(np.float32)
E=np.array((345.,184.));u=np.array((93.,27.));u/=np.linalg.norm(u)
T=(X-E[0])*u[0]+(Y-E[1])*u[1]
def poli(P,b=.7):
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],255,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),b)
brazo=[(330,158),(345,164),(358,171),(380,178),(402,186),(420,192),(436,194),(446,192),(462,200),(466,225),(456,238),(436,238),(428,226),(415,215),(398,209),(380,204),(360,199),(345,203),(328,198)]
arriba=[(404,172),(409,159),(420,149),(435,141),(450,143),(468,148),(484,157),(494,170),(493,188),(482,196),(464,200),(446,197),(428,193),(411,186)]
abajo=[(392,246),(396,238),(408,234),(430,231),(450,233),(468,239),(479,248),(480,264),(473,273),(462,278),(453,283),(436,282),(420,278),(408,271),(397,262)]
mango=[(434,188),(466,188),(466,240),(434,240)]
mac=np.clip(poli(brazo)*np.clip((T+2)/3+.5,0,1),0,1)
tapa_=np.zeros((H,W),np.uint8);cv2.circle(tapa_,(int(E[0]*16),int(E[1]*16)),int(14.5*16),255,-1,cv2.LINE_AA,4);tapa_=tapa_.astype(np.float32)/255
V_=(X-E[0])*(-u[1])+(Y-E[1])*u[0]
mac=mac*np.where(T<12,np.clip(14.5+np.clip(T,0,12)*.25-np.abs(V_),0,1),1.)
disc=np.clip(poli(arriba)+poli(abajo)+poli(mango),0,1)
PZ=(F0*np.clip(np.maximum(mac,disc)+tapa_,0,1)[...,None]).astype(np.float32)
# --- cuerpo sin antebrazo ni mancuerna
quita=np.clip(np.maximum(cv2.dilate(poli(brazo,.7),np.ones((13,13)))*np.clip((T-1)/3+.5,0,1),cv2.dilate(disc,np.ones((7,7)))*np.clip((X-375)/4,0,1)),0,1)*(1-tapa_)
R_=np.hypot(X-E[0],Y-E[1])
quita=np.maximum(quita,np.clip((T-3)/2+.5,0,1)*np.clip((34-R_)/2,0,1)*(Y<199)*(1-tapa_))
body=F0*(1-quita)[...,None]
# lo que el disco de abajo tapaba del tronco: tela negra con el contorno de la espalda
sil=poli([(366,226),(394,240),(408,248),(419,262),(426,282),(428,296),(400,300),(366,270)],.8)
hueco=((quita>.02)&(sil>.02)).astype(np.uint8)
d=des(F0).astype(np.uint8);rgb=d[...,:3].copy()
ref=(Y>255)&(Y<330)&(X>350)&(X<415)&(d[...,3]>250)&(d[...,:3].max(-1)<60)&(quita<.02)
col=d[...,:3][ref].mean(0);rng=np.random.default_rng(4)
tela=np.clip(col+cv2.GaussianBlur(rng.normal(0,5,(H,W)).astype(np.float32),(0,0),.8)[...,None],0,255)
zr=cv2.dilate(((quita>.02)&(sil>.02)).astype(np.uint8),np.ones((5,5)))
sm=cv2.inpaint(rgb,np.where((quita>.02)|(d[...,3]<200),255,0).astype(np.uint8),6,cv2.INPAINT_TELEA).astype(np.float32)
sm=np.clip(cv2.GaussianBlur(sm,(0,0),2)*.4+tela*.6,0,56)
w=cv2.GaussianBlur(zr.astype(np.float32),(0,0),1.5)*sil
relleno=np.dstack([sm*sil[...,None],sil*255]).astype(np.float32)
body=(body*(1-w)[...,None]+relleno*w[...,None]).astype(np.float32)
# --- brillo del triceps
MU=poli([(268,152),(280,144),(300,147),(322,158),(346,170),(352,182),(340,190),(318,192),(296,186),(280,176)],3)
FB=fibras((H,W),15)
def gira(z,ang):
    M=cv2.getRotationMatrix2D((float(E[0]),float(E[1])),-ang,1.)
    r=np.clip(cv2.warpAffine(z,M,(W,H),flags=cv2.INTER_CUBIC),0,255);r[...,:3]=np.minimum(r[...,:3],r[...,3:]);return r.astype(np.float32)
ANG0=84.
def pinta(r):
    z=sobre(gira(PZ,ANG0*(1-r)),sobre(body,L));m=MU*np.clip((body[...,3]-100)/100,0,1)
    z=(np.clip(encender((z/255.).astype(np.float32),[(m,FB,.85)],.3+.7*r),0,1)*255).astype(np.float32);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z
def marg_(g):g=g.copy();g[:,-3:]=0;g[:,:2]=0;return g
def final(z):return marg_(des(np.round(pre(mayor(des(z))))))
def fase(i,n=108):
    t=i/n
    def s(a):a=min(max(a,0),1);return a*a*(3-2*a)
    if t<.06:return 0.
    if t<.44:return s((t-.06)/.38)
    if t<.58:return 1.
    return 1-s((t-.58)/.40)
if __name__=='__main__':
    if sys.argv[1]=='ver':
        J=eval(sys.argv[2]);R=[]
        for r in J:
            im=Image.fromarray(final(pinta(r)));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);R.append(bg.convert('RGB'))
        g=Image.new('RGB',(560*len(R),752))
        for j,x in enumerate(R):g.paste(x,(560*j,0))
        g.save('v/b4_ph6.png')
    else:
        import time;T0=time.time();os.makedirs('/tmp/b4_phc',exist_ok=True);Q=[]
        for i in range(108):
            r=round(fase(i),3);f=f'/tmp/b4_phc/{int(r*1000):04d}.npy'
            if not os.path.exists(f):
                if time.time()-T0>45:print('falta, repetir',i);sys.exit()
                np.save(f,final(pinta(r)))
            Q.append(np.load(f))
        os.makedirs('rG',exist_ok=True);guardar(np.stack(Q),[42,42,41]*36,'rG/patada-de-triceps-con-mancuerna.webp',90);print('listo')
