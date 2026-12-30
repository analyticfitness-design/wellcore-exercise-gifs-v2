# 171 giro ruso hombre: la suela del tenis de adelante queda negra, solida y pegada al tenis
import sys,numpy as np,cv2
from reparar import leer,guardar
from pose import pre,des
F,D=leer('t3/giro-ruso-abdominal.webp');H,W=752,560;n=len(F)
g=lambda f:(f[...,:3].mean(-1)*(f[...,3]/255)+200*(1-f[...,3]/255)).astype(np.float32)
def pol(P,s=.7):
    m=np.zeros((H*4,W*4),np.uint8);cv2.fillPoly(m,[np.round(np.array(P,float)*4+1.5).astype(np.int32)],255);a=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255;return cv2.GaussianBlur(a,(0,0),s) if s else a
SUELA=[(48,454.5),(55,456.5),(63,461.5),(70,466),(80,471),(90,474.5),(100,476.5),(110,478),(120,480),(126,483),(131,485.5),(139,486),(141,490),(139.5,498),(135,501.5),(128,501.5),(119,498.5),(109,493.5),(99,490.5),(89,488.5),(80,484.5),(69,477.5),(59,469.5),(51,461.5),(47,455.5)]
BAJO=[(44,448),(60,452),(80,462),(100,468),(120,471),(138,474),(147,470),(146,492),(141,503),(130,506),(115,501),(100,495),(85,491),(70,482),(55,473),(44,462)]
# pieza fija: el cuadro 0 con la suela pintada de negro
P=F[0].astype(np.float32).copy();L=P[...,:3]@np.float32([.3,.59,.11]);ms=cv2.dilate((pol(SUELA,0)>.3).astype(np.uint8),np.ones((3,3))).astype(np.float32);ms=cv2.GaussianBlur(ms,(0,0),.7)
claro=np.clip((L-55)/35,0,1)*ms;claro=cv2.GaussianBlur(cv2.dilate(claro.astype(np.float32),np.ones((3,3))),(0,0),.5)*ms
nuevo=(12+L*.13)[...,None]*np.float32([1.0,.99,1.04]);P[...,:3]=P[...,:3]*(1-claro[...,None])+nuevo*claro[...,None]
PP=pre(P.round().astype(np.uint8))
tpl=g(F[0]);mk=pol([(58,432),(92,430),(98,440),(125,440),(135,462),(135,474),(100,472),(70,462),(56,450)],0);mk=(mk>.5).astype(np.float32)
x0,y0,x1,y1=54,428,138,476;T=tpl[y0:y1,x0:x1];Mk=mk[y0:y1,x0:x1];c0=(96,455)
def mov(i,ini):
    im=g(F[i]);mejor=None
    for a in np.arange(-10,10.5,1.0):
        R=cv2.getRotationMatrix2D(c0,float(a),1.0);Tr=cv2.warpAffine(tpl,R,(W,H),flags=cv2.INTER_LINEAR);Mr=cv2.warpAffine(mk,R,(W,H),flags=cv2.INTER_NEAREST)
        ys,xs=np.nonzero(Mr);bx0,bx1,by0,by1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
        r=cv2.matchTemplate(im[by0-24:by1+24,bx0-16:bx1+16],Tr[by0:by1,bx0:bx1],cv2.TM_SQDIFF,mask=Mr[by0:by1,bx0:bx1]);r=r/Mr.sum();v,_,l,_=cv2.minMaxLoc(r)
        if mejor is None or v<mejor[0]:
            def sub(p,n,e):
                if 0<p<n-1:
                    q,w,z=e(p-1),e(p),e(p+1);d=q-2*w+z;return p+(.5*(q-z)/d if d>0 else 0)
                return p
            px=sub(l[0],r.shape[1],lambda k:r[l[1],k]);py=sub(l[1],r.shape[0],lambda k:r[k,l[0]]);mejor=(v,a,px-16,py-24,R)
    v,a,dx,dy,R=mejor;M=R.copy();M[0,2]+=dx;M[1,2]+=dy;return M.astype(np.float32)
o=[];M=np.float32([[1,0,0],[0,1,0]]);Ms=[]
for i in range(n):M=mov(i,M);Ms.append(M.copy())
Ms=np.array(Ms);k=np.array([1,2,3,2,1],np.float32);k/=k.sum()
Ms=np.stack([sum(k[j]*np.roll(Ms,2-j,axis=0) for j in range(5))][0])
zona=np.clip(pol(BAJO,1.2),0,1)
for i in range(n):
    A=Ms[i].astype(np.float32);q=cv2.warpAffine(PP,A,(W,H),flags=cv2.INTER_CUBIC).clip(0,255);z=cv2.warpAffine(zona,A,(W,H),flags=cv2.INTER_LINEAR)[...,None]
    f=pre(F[i]);f=f*(1-z)+q*z;o.append(des(f))
guardar(np.stack(o),D,'rG/giro-ruso-abdominal.webp',90)
print(np.round(Ms[::9].reshape(-1,6),2).tolist())
