import numpy as np,cv2
from b5_com import *
def rojo_detalle(p,zona,piel_z,u0=.50,med=7,suave=.7):
    """rojo anatomico -> piel conservando el relieve (luz y sombra del musculo); borra las lineas pintadas."""
    u=des(p);rgb=u[...,:3].astype(np.float32);al=u[...,3]
    r,g=rgb[...,0],rgb[...,1];sat=(r-g)/np.maximum(r,1)
    nucleo=((sat>u0)&(r>58)&(zona>.5)&(al>30)).astype(np.uint8)
    cer=cv2.morphologyEx(nucleo,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    w=np.maximum(cer.astype(np.float32),np.clip((sat-(u0-.08))/.10,0,1)*(r>58)*cv2.dilate(nucleo,np.ones((7,7))))*(zona>.3)*(al>30)
    w=cv2.GaussianBlur(w.astype(np.float32),(0,0),.8)
    lab=cv2.cvtColor(rgb.clip(0,255).astype(np.uint8),cv2.COLOR_RGB2LAB)
    L=lab[...,0];Lm=cv2.medianBlur(L,med).astype(np.float32)
    sk=(piel_z>.5)&(al>250)&(sat>.18)&(sat<.46)&(r>90)&(w<.05)
    anillo=(cv2.dilate((w>.5).astype(np.uint8),np.ones((15,15)))>0)&(w<.1)&(al>250)&(sat>.18)&(sat<.46)&(r>70)
    Ls=L[sk].astype(np.float32);rd=w>.6
    if rd.sum()<30 or len(Ls)<50:return p
    a_=lab[...,1][sk].astype(np.float32);b_=lab[...,2][sk].astype(np.float32)
    o=np.argsort(Ls);x=Ls[o]
    k=max(len(x)//25,5);ker=np.ones(k)/k
    xs=np.convolve(x,ker,'valid');as_=np.convolve(a_[o],ker,'valid');bs=np.convolve(b_[o],ker,'valid')
    mr,sr=Lm[rd].mean(),max(Lm[rd].std(),3)
    mt=L[anillo].mean() if anillo.sum()>40 else Ls.mean()
    gan=float(np.clip(Ls.std()/sr,.7,1.25))
    Ln=np.clip(mt+(Lm-mr)*gan,x[0],x[-1])
    Ln=cv2.GaussianBlur(Ln.astype(np.float32),(0,0),suave) if suave else Ln.astype(np.float32)
    an=np.interp(Ln,xs,as_);bn=np.interp(Ln,xs,bs)
    nl=np.dstack([Ln,an,bn]).clip(0,255).astype(np.uint8)
    nueva=cv2.cvtColor(nl,cv2.COLOR_LAB2RGB).astype(np.float32)
    # contorno pintado: en el borde solo se quitan las lineas finas y el tono rosado, sin cambiar la luz
    borde=cv2.dilate(cer,np.ones((11,11))).astype(np.float32)*(zona>.3)*(al>200)*(L>45)
    Lb=cv2.medianBlur(L,9).astype(np.float32)
    nb=cv2.cvtColor(np.dstack([Lb,np.interp(Lb,xs,as_),np.interp(Lb,xs,bs)]).clip(0,255).astype(np.uint8),cv2.COLOR_LAB2RGB).astype(np.float32)
    wb=cv2.GaussianBlur(borde,(0,0),1.2)*np.clip((sat-.30)/.12,0,1)*np.clip(1-w*1.0,0,1)
    rgb=rgb*(1-wb[...,None])+nb*wb[...,None]
    w=w[...,None]
    u[...,:3]=(rgb*(1-w)+nueva*w).round().clip(0,255).astype(np.uint8)
    return pre(u).astype(np.float32)

def solido(p):
    """RIFE deja el interior del cuerpo medio transparente y halos fuera: interior opaco, halo fuera.
    RIFE mezcla color y alfa por separado: dentro se conserva el color (premultiplicado) tal cual."""
    p=p.astype(np.float32);al=p[...,3]
    k5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    s=cv2.morphologyEx((al>165).astype(np.uint8),cv2.MORPH_CLOSE,k5)
    n,lb,st,_=cv2.connectedComponentsWithStats(1-s,connectivity=4)
    for c in range(1,n):
        if st[c,4]<90:s[lb==c]=1          # huecos chicos dentro del cuerpo
    dentro=cv2.GaussianBlur(cv2.erode(s,np.ones((3,3))).astype(np.float32),(0,0),.7)*(al>40)
    fuera=cv2.GaussianBlur(cv2.dilate(s,np.ones((3,3))).astype(np.float32),(0,0),.7)
    rampa=np.clip((al-70)/130,0,1)
    f=fuera+(1-fuera)*rampa
    o=p*f[...,None]
    a2=np.maximum(o[...,3],255*dentro)
    o[...,3]=a2
    o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    return o.astype(np.float32)

def sin_hilo(p,caja=(355,150,445,330)):
    """borra el hilo que deja el recorte del brazo de arriba junto a los dedos."""
    x0,y0,x1,y1=caja
    s=(p[y0:y1,x0:x1,3]>100).astype(np.uint8)
    m=cv2.dilate(cv2.erode(s,np.ones((3,3))),np.ones((5,5))).astype(np.float32)
    m=cv2.GaussianBlur(m,(0,0),.6)
    o=p.copy();o[y0:y1,x0:x1]*=m[...,None]
    return o

def sin_reloj(f):
    """muneca sin banda negra (la figura de frente no la lleva): contorno y piel interpolados."""
    o=f.copy();ya,yb=257,272
    def bordes(y):
        xs=np.where(f[y,360:420,3]>128)[0]+360;return float(xs.min()),float(xs.max()+1)
    la,ra=bordes(ya);lb,rb=bordes(yb)
    def fila(y,l,r,t):
        xs=l+t*(r-l-1);i=np.floor(xs).astype(int);w=(xs-i)[:,None]
        return f[y,i,:3]*(1-w)+f[y,np.minimum(i+1,int(r)-1),:3]*w
    X_=np.arange(360,420)
    for y in range(ya+1,yb):
        k=(y-ya)/(yb-ya);l=la+(lb-la)*k;r=ra+(rb-ra)*k
        cub=np.clip(np.minimum(X_+1-l,r-X_),0,1)
        t=np.clip((X_+.5-l)/(r-l),0,1)
        col=fila(ya,la,ra,t)*(1-k)+fila(yb,lb,rb,t)*k
        fuera=(X_<l-1)|(X_>r)
        o[y,360:420,:3]=col.round().clip(0,255)
        o[y,360:420,3]=(255*cub).round()
    return o

def tono(p,da,db,dl=0.):
    """corre el tono de la piel (no toca ropa, pelo ni ojos) en una capa premultiplicada."""
    d=des(p);rgb=d[...,:3].astype(np.float32);r,g,b=rgb[...,0],rgb[...,1],rgb[...,2];sat=(r-g)/np.maximum(r,1)
    w=np.clip((sat-.10)/.10,0,1)*np.clip((r-45)/25,0,1)*(g>b-8)
    w=cv2.GaussianBlur(w.astype(np.float32),(0,0),1.0)[...,None]
    lab=cv2.cvtColor(d[...,:3].copy(),cv2.COLOR_RGB2LAB).astype(np.float32)
    lab+=np.array((dl,da,db),np.float32)
    n=cv2.cvtColor(lab.clip(0,255).astype(np.uint8),cv2.COLOR_LAB2RGB).astype(np.float32)
    d[...,:3]=(rgb*(1-w)+n*w).round().clip(0,255).astype(np.uint8)
    return pre(d).astype(np.float32)
