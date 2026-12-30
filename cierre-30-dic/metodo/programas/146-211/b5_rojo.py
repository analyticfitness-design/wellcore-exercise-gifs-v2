"""Quita un tinte rojo conservando el relieve: en LAB deja L y pone el color de la piel limpia."""
import numpy as np,cv2
from b5_com import *
def limpia(f,zona,ref):
    f=f.copy();lab=cv2.cvtColor(f[...,:3],cv2.COLOR_RGB2LAB).astype(np.float32)
    x0,y0,x1,y1=ref;m=(f[y0:y1,x0:x1,3]>200)&(lab[y0:y1,x0:x1,0]>70);S=lab[y0:y1,x0:x1][m]
    Ls,a_s,bs=np.median(S,axis=0)
    L,a,b=lab[...,0],lab[...,1],lab[...,2]
    Z=poli(zona,1.5)
    w=np.clip((a-a_s-3)/7,0,1)*Z*(f[...,3]>20)
    w=cv2.dilate(w.astype(np.float32),np.ones((3,3)));w=cv2.GaussianBlur(w,(0,0),1.2)*Z
    piel=np.clip((L-45)/35,0,1)
    # luminancia: igualar la media de la zona tenida a la de la piel limpia (suave)
    q=w*piel;mL=cv2.GaussianBlur((L*q).astype(np.float32),(0,0),22)/np.maximum(cv2.GaussianBlur(q.astype(np.float32),(0,0),22),1e-3)
    Ln=np.clip(L+(Ls-mL)*.6*piel,0,255)
    an=a_s*piel+128*(1-piel)+np.clip(a-a_s,-6,6)*.3*piel;bn=bs*piel+128*(1-piel)
    lab[...,0]=L*(1-w)+Ln*w;lab[...,1]=a*(1-w)+an*w;lab[...,2]=b*(1-w)+bn*w
    f[...,:3]=cv2.cvtColor(lab.clip(0,255).astype(np.uint8),cv2.COLOR_LAB2RGB);return f
