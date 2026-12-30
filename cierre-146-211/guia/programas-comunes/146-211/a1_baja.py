"""torre de polea baja completa (de curl-femoral-en-polea), sin la persona; polea hacia la derecha. torre_baja() -> objeto; t(h) la dibuja con las pesas h px arriba. POLEA = salida del cable"""
from a1_base import *
def _limpia(f):
    H,W=f.shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32);s=f[...,:3].astype(int);p=pre(f)
    # postes: filas 185..280 se copian de filas limpias (son verticales)
    for x0,x1 in((374,406),(460,497)):
        a=p[284:324,x0:x1];n=0
        L=[a,a[::-1]];y=185
        while y<284:
            h=min(40,284-y);p[y:y+h,x0:x1]=L[n%2][:h] if n%2==0 else L[1][:h];y+=h;n+=1
    m=np.ones((H,W),np.float32);m[:,:285]=0;m[(Y<570)&(X<374)]=0;m[(Y>184)&(Y<284)&(((X>=406)&(X<460))|(X>=497))]=0
    m[(X<346)&(Y<628)]=0
    q=((s[...,0]-s[...,2])>45);m[cv2.dilate((q&~((Y>184)&(Y<284))).astype(np.uint8),np.ones((3,3)))>0]=0
    # el larguero gris de atrás y sombras claras del piso
    c=(p[...,:3].min(-1)>105)&(p[...,3]<235)&(Y>600);m[c]=0
    p=p*m[...,None];p[p[...,3]<40]=0;return p
class Baja:
    def __init__(s):
        F=carga('curl-femoral-en-polea',[0,24]);s.A=_limpia(F[0]);b=_limpia(F[1]);H,W=s.A.shape[:2]
        s.F=s.A.copy();x0,x1=393,468;s.x=(x0,x1)
        s.B=np.zeros_like(b);s.B[340:380,402:458]=b[340:380,402:458];s.B[380:477,x0:x1]=b[380:477,x0:x1]          # bloque que sube
        z=s.F[:,x0:x1];z[340:515]=0;z[515:606]=b[515:606,x0:x1]              # bloque de abajo
        v=b[482:510,x0:x1].copy();v[...,3]=np.where(v[...,3]>90,v[...,3],0);v[v[...,3]==0]=0
        v[:,:14]=0;v[:,64:]=0
        for k in range(5):z[515-28*(k+1):515-28*k]=v if k%2==0 else v[::-1]
        w=s.A[284:324,374:406]
        for k in range(6):
            y0=340+k*30;t=(w if k%2 else w[::-1])[:30];h=min(30,515-y0);s.F[y0:y0+h,374:406]=t[:h]
    def __call__(s,h):
        """h>=0: pesas arriba"""
        H,W=s.F.shape[:2];o=s.F.copy();o[340:int(505-h),407:462]=0;
        B=cv2.warpAffine(s.B,np.float32([[1,0,0],[0,1,41-h]]),(W,H),flags=cv2.INTER_LINEAR);B[515:]=0 if h<1 else B[515:]
        # guías por encima del bloque
        y=int(383-h);o=sobre(B,o);return o[:,::-1]
POLEA=(560-354.,600.)
if __name__=='__main__':
    t=Baja();ver([des(t(h)) for h in(0,20,45,70)],'va1/t.jpg',4,1.1,0)
