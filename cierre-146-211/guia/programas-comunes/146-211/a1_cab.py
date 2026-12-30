"""153 extensión de tríceps sobre la cabeza en polea con cuerda, hombre (corrección): la cuerda entera, el cable y la torre de polea baja. python3 a1_cab.py [ver '[j]' caja k cols]"""
import sys
from a1_base import *
from a1_baja import Baja,POLEA
from a1_torre import cable
IX=[48,46,44,42,40,38,36,34,32,30,28,26,24,22,20,18,16,14,12,10,8]
BO={48:(258,110),46:(259,108),44:(260,101),40:(262,91),36:(266,78),32:(268,68),28:(273,57),24:(278,47),18:(294,30),12:(304,24),8:(306,22)}
DX,DY=66,20             # cuánto se corre la persona
TX,TY=-14,0
def base():
    F=carga('extension-de-triceps-sobre-cabeza-en-polea-con-cuerda');H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W].astype(np.float32);O=[];SP=None
    for i in IX:
        f=F[i].copy();s=f[...,:3].astype(int);b=llave(BO,i)
        lg=(s.min(-1)>75)&(s.max(-1)-s.min(-1)<45)&(np.abs(X-359)<14)&(np.abs(Y-231)<14);z=cv2.GaussianBlur(cv2.dilate(lg.astype(np.uint8),np.ones((5,5))).astype(np.float32),(0,0),.7)[...,None];f[...,:3]=(f[...,:3]*(1-z)+np.array([25,26,28])*z).round().astype(np.uint8)
        # restos blancos del fondo
        bl=(s.min(-1)>120)&(s.max(-1)-s.min(-1)<26)&(Y>b[1]+20)&(Y<215)&(X<306);f[cv2.dilate(bl.astype(np.uint8),np.ones((3,3)))>0]*=0
        p=pre(f);pi=cv2.morphologyEx(((s[...,0]-s[...,2]>24)&(f[...,3]>140)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)));e=np.full(H,0.)
        for y in range(H):
            x=np.where(pi[y])[0];e[y]=x[0] if len(x) else 560
        y0=int(b[1]+16);e[:y0]=0;e[254:320]=np.minimum(e[254:320],252);e[320:]=0;e[254:320]=np.where(e[254:320]>0,252,0);k=e.copy();k[y0:254]=cv2.GaussianBlur(np.minimum(e[y0:254],320).astype(np.float32)[:,None],(1,5),1.2)[:,0]
        m=np.clip(X-k[:,None]+1.2,0,1)
        if SP is None:
            z=(1-m)*(Y>y0+10)*(Y<288);z*=(~((s[...,0]-s[...,2])>24));SP=p*z[...,None]
        q=p*m[...,None];q[(X<247)&(Y>250)&(Y<600)]=0;O.append(q)
    return O,SP
def monta(p,i,sp,t):
    H,W=p.shape[:2];b=np.array(llave(BO,i),float);b0=np.array(BO[48],float);P=np.array([POLEA[0]+TX-DX,POLEA[1]+TY-DY]);c0=np.array([229.5,284.])
    a=lambda v:np.degrees(np.arctan2(*(P-v)));an=(a(b)-a(b0))
    M=cv2.getRotationMatrix2D(tuple(b0),float(an),1.);M[:,2]+=b-b0;s=np.clip(cv2.warpAffine(sp,M.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC),0,255);s[...,:3]=np.minimum(s[...,:3],s[...,3:]);c=M@np.r_[c0,1]
    L=np.hypot(*(P-c));L0=np.hypot(*(P-c0));A=np.float32([[1,0,DX],[0,1,DY]]);g=lambda q:cv2.warpAffine(q.astype(np.float32),A,(560,752))
    z=t(max(0,(L-L0))*.62);z=cv2.warpAffine(z,np.float32([[1,0,TX],[0,1,TY]]),(560,752));z=np.pad(z,((0,752-z.shape[0]),(0,0),(0,0))) if z.shape[0]<752 else z[:752]
    z=sobre(cable(752,560,c+[DX,DY],P+[DX,DY]),z);z=sobre(g(s),z);return sobre(g(p),z)
def todo():
    K,sp=base();t=Baja();c=np.array([llave(BO,i) for i in IX]);D=np.hypot(*np.diff(c,axis=0).T);D=D+.15*D.mean();print(D.round(1));S=Paso(K,56,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(108);G=[]
    for i in range(108):
        p,y=S(PS[i]);G.append(orilla.orilla(des(monta(p,48-2*y,sp,t))))
    guardar(np.stack(G),[42,42,41]*36,'rA/extension-de-triceps-sobre-cabeza-en-polea-con-cuerda.webp',90)
if __name__=='__main__':
    if len(sys.argv)<2:todo()
    else:
        K,sp=base();t=Baja();ver([des(monta(K[j],IX[j],sp,t)) for j in eval(sys.argv[2])],'va1/c.jpg',int(sys.argv[5]),float(sys.argv[4]),0,caja=eval(sys.argv[3]))
