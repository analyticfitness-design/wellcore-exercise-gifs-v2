"""164 press francés con barra EZ (hombre): la barra recta se dobla en EZ y las manos quedan en la parte inclinada. python3 a2_ez.py [foto]"""
import sys
from a2_lib import *
from scipy.interpolate import PchipInterpolator
H,W=752,560
MA={0:[(176,303),(236,287)],2:[(172,290),(230,268)],4:[(168,270),(218,250)],5:[(168,248),(220,231)],6:[(171,234),(221,215)],7:[(180,211),(226,199)],10:[(188,165),(237,153)],13:[(212,128),(258,117)],16:[(225,121),(278,107)],20:[(234,121),(289,106)]}
AM={0:-.8,2:-.75,4:-.5,6:-.1,7:.25,10:.75,13:1,20:1}
def dobla(p,L,R,A,gx,gy,ancho=(9,32)):
    L,R=np.array(L,float),np.array(R,float);g=np.linalg.norm(R-L);u=(R-L)/g;n=np.array([u[1],-u[0]]);c=(L+R)/2   # n apunta arriba
    s=(gx-c[0])*u[0]+(gy-c[1])*u[1];d=(gx-c[0])*n[0]+(gy-c[1])*n[1];h=g/2
    K=[0,h-15,h,h+16,h+30,h+44,h+60];V=[A*.72,A,0,-A,-A*.55,0,0];D=np.interp(np.abs(s),np.linspace(0,h+60,200),cv2.GaussianBlur(np.interp(np.r_[-np.linspace(0,h+60,200)[1:40][::-1],np.linspace(0,h+60,200)],np.r_[-np.array(K[1:])[::-1],K],np.r_[V[1:][::-1],V])[None].astype(np.float32),(0,0),3.2)[0][39:],right=0)
    w=1-np.clip((np.abs(d-D*.5)-ancho[0])/(ancho[1]-ancho[0]),0,1);w=w*w*(3-2*w);D=D*w
    return cv2.remap(p,(gx-D*n[0]).astype(np.float32),(gy-D*n[1]).astype(np.float32),cv2.INTER_CUBIC).clip(0,255)
def claves(K):
    F,_=leer('g/press-frances-con-barra.webp');F=verde(F);k=sorted(MA);ka=sorted(AM);o=[];gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(747,dtype=np.float32))
    for i in K:
        p=a560(orilla.orilla(F[i]));gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(p.shape[0],dtype=np.float32));L,R=inter(k,[MA[a] for a in k],i);A=np.interp(i,ka,[AM[a] for a in ka])*8
        q=dobla(p,L,R,A,gx,gy);z=np.zeros((H,W,4),np.float32);z[:q.shape[0]]=q[:H]
        # el tubo de la izquierda termina dentro del cuadro
        z=cv2.remap(z,np.where(np.arange(W)[None]<48,48-(48-np.arange(W))*48/42.,np.arange(W)).astype(np.float32).repeat(H,0),np.arange(H,dtype=np.float32)[:,None].repeat(W,1),cv2.INTER_LINEAR)
        z=np.minimum(z,z[...,3:]) if 0 else z;z[...,:3]=np.minimum(z[...,:3],z[...,3:]);o.append(np.round(z))
    return o
_y,_x=np.mgrid[:H,:W].astype(np.float32);PU=np.where((_x>533)&(np.abs(_y-515)<25),np.clip(11.2-np.hypot(_x-533,(_y-515.5)*.95),0,1),1)[...,None]
def final(z,A):return des(cv2.warpAffine(z.astype(np.float32),A,(W,H),flags=cv2.INTER_AREA).clip(0,255)*PU)
if __name__=='__main__':
    K=list(range(0,21));P=claves(K);A=np.float32([[.94,0,17],[0,.94,40]])
    if len(sys.argv)>1:guardar(np.stack([final(p,A) for p in P]),100,'va2/ez.webp');sys.exit()
    n=108;r=recorrido(n,.38,.12,.45);G,ix=cuadros(P,r)
    guardar(np.stack([final(g,A) for g in G]),[42,42,41]*(n//3),'rB/press-frances-con-barra-ez.webp',90)
