"""Rellena un tramo de cuadros borrosos entre dos buenos, con flujo óptico en los dos sentidos."""
import numpy as np,cv2
def puente(A,B,k,corte=None):
    """k cuadros entre A y B (RGBA uint8)."""
    pm=lambda f:np.dstack([f[...,:3].astype(np.float32)*(f[...,3:]/255.),f[...,3].astype(np.float32)]).astype(np.float32)
    g=lambda f:np.clip(pm(f)[...,:3].mean(-1)+(255-f[...,3])*.9,0,255).astype(np.uint8)
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(1);d.setPatchSize(16);d.setVariationalRefinementAlpha(40.)
    a,b=g(A),g(B);u,v=d.calc(a,b,None),d.calc(b,a,None);H,W=a.shape;X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32));P,Q=pm(A),pm(B);R=[]
    for j in range(1,k+1):
        t=j/(k+1);t=float(t);ua,ub=u*t,v*(1-t)
        for _ in range(4):
            ua=cv2.remap(u,X-ua[...,0],Y-ua[...,1],1)*t;ub=cv2.remap(v,X-ub[...,0],Y-ub[...,1],1)*(1-t)
        p,q=cv2.remap(P,X-ua[...,0],Y-ua[...,1],1),cv2.remap(Q,X-ub[...,0],Y-ub[...,1],1)
        dif=np.clip(np.abs(p-q).max(-1)/60,0,1)[...,None];w=t*(1-dif)+dif*np.clip((t-.5)*8+.5,0,1);o=p*(1-w)+q*w;o=o if corte is None else (p if t<corte else q);al=o[...,3:];R.append(np.dstack([np.where(al>1,o[...,:3]*255/np.maximum(al,1),0),al]).clip(0,255).round().astype(np.uint8))
    return R

def palanca(A,B,R,z=1.668):
    """Press inclinado: el brazo de la máquina pasa por detrás de la cabeza y el flujo lo rompe; se gira el del cuadro bueno."""
    from reparar import detras
    H,W=B.shape[:2];m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.round(np.array([(176,72),(196,38),(240,26),(300,34),(345,56),(356,90),(330,84),(292,66),(240,49),(207,57),(194,76)])*z).astype(np.int32)],1);L=B.copy();g=L[...,:3].max(-1).astype(int)-L[...,:3].min(-1)<26;L[...,3]=np.where((m>0)&g,L[...,3],0);o=[]
    for j,r in enumerate(R):
        t=(j+1)/(len(R)+1);r=r.copy();a=(r[...,3]>120).astype(np.uint8);k=cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(11,11)));k=cv2.GaussianBlur(cv2.dilate(k,np.ones((3,3))).astype(np.float32),(0,0),.8);s=r[...,:3].astype(int);piel=(s[...,0]-s[...,2]>30);r[...,3]=np.where(piel|(np.arange(H)[:,None]<120*z)&(np.arange(W)[None]<350*z),r[...,3]*k,r[...,3]).astype(np.uint8)
        y=int((70-6*0)*z);r[:y,int(283*z):int(338*z),3]=0
        p=np.float32([(317,115),(609,132)]);q=np.float32([(300+17*t,213-98*t),(582+27*t,138-6*t)]);M,_=cv2.estimateAffinePartial2D(p,q);o.append(detras(r[None],cv2.warpAffine(L,M,(W,H)))[0])
    return o
