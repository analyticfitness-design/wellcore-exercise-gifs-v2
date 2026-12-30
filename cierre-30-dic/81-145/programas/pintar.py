from comun import *
from musculo import mascara,fibras,encender
def pintar(p,polis,angs,borde=2.0,fuerza=.86,gana=1.1):
    """p premultiplicado 0..255. Piel y tela se encienden por separado, cada una con su propia luz."""
    H,W=p.shape[:2]; t=(p/255).astype(np.float32)
    for pol,ang in zip(polis,angs):
        m=mascara((H,W),pol,borde)*(t[...,3]>.9)
        c=t[...,:3]/np.maximum(t[...,3:],1e-3)
        piel=cv2.GaussianBlur(((c[...,0]-c[...,2]>.16)&(c[...,0]>.35)).astype(np.float32),(0,0),.8)
        fb=fibras((H,W),ang,largo=9,fino=.8)
        for parte,g in ((piel,.97),(1-piel,1.12)):
            w=m*parte
            if w.sum()<3: continue
            antes=t.copy(); n=encender(t,[(w,fb,fuerza)],1.0)
            if g*gana!=1: n=antes+(n-antes)*1.0; n[...,0]=np.where(w>.01,np.minimum(n[...,0]*(1+(g*gana-1)*w),n[...,3]),n[...,0])
            t=n
    return (t*255).astype(np.float32)
