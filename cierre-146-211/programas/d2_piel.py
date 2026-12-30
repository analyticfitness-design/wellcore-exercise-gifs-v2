import numpy as np,cv2
from b5_com import *
def rojo_a_piel(p,zona,skin_zona,fuerza=1.,contraste=.9,liso=.55,igual=.85,lineas=0,u0=.52):
    """p premultiplicada. Cambia el rojo anatomico dentro de `zona` por piel (misma forma y sombras)."""
    u=des(p);rgb=u[...,:3].astype(np.float32);al=u[...,3]
    r,g,b=rgb[...,0],rgb[...,1],rgb[...,2];sat=(r-g)/np.maximum(r,1)
    w=np.clip((sat-u0)/(.10 if u0>.45 else .05),0,1)*np.clip((r-58)/14,0,1)
    nucleo=(w>.6).astype(np.uint8)
    w=np.maximum(w,np.clip((sat-(u0-.07 if u0>.45 else u0-.02))/.10,0,1)*np.clip((r-58)/14,0,1)*cv2.dilate(nucleo,np.ones((9,9))))
    if lineas:
        cer=cv2.morphologyEx((w>.5).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(lineas,lineas)))
        w=np.maximum(w,cer.astype(np.float32)*(rgb.max(-1)>60))
    w=(w*zona*(al>30)).astype(np.float32)
    w=cv2.GaussianBlur(w,(0,0),1.0)
    L=rgb@np.array([.3,.59,.11],np.float32)
    sk=(skin_zona>.5)&(al>250)&(sat>.18)&(sat<min(.46,u0))&(r>90)
    Ls=np.sort(L[sk]);cols=rgb[sk][np.argsort(L[sk])]
    rd=(w>.5)
    if rd.sum()<30 or len(Ls)<50:return p
    Lr=np.sort(L[rd])
    # cuantiles del rojo -> cuantiles de la piel (se conserva el orden claro/oscuro)
    q=np.interp(L,Lr,np.linspace(0,1,len(Lr)))
    q=.5+(q-.5)*contraste
    # se borra el contorno pintado del musculo: sombra suave dentro de la zona
    m=(w>.4).astype(np.float32);qb=cv2.GaussianBlur((q*m).astype(np.float32),(0,0),4)/np.maximum(cv2.GaussianBlur(m,(0,0),4),1e-3)
    q=np.where(m>0,q*(1-liso)+qb*liso,q)
    k=(q*(len(Ls)-1)).astype(int).clip(0,len(Ls)-1)
    N=8;lut=np.array([np.median(cols[max(0,int(j*(len(Ls)-1)/255)-len(Ls)//60):int(j*(len(Ls)-1)/255)+len(Ls)//60+1],axis=0) for j in range(256)])
    lut=cv2.GaussianBlur(lut.astype(np.float32),(1,0),0,sigmaY=3) if False else lut.astype(np.float32)
    j=(k*255//(len(Ls)-1))
    nueva=lut[j]
    nueva=cv2.bilateralFilter(nueva.astype(np.float32),5,18,2)
    w=(w*fuerza)[...,None]
    # el tono se iguala con la piel de alrededor (sin borde de parche)
    m=(w[...,0]>.5).astype(np.float32);an=((cv2.dilate(m,np.ones((9,9)))>0)&(w[...,0]<.1)&(al>250)&(sat>.2)&(sat<min(.43,u0))&(r>90)).astype(np.float32)
    def nc(img,q,s):
        d=cv2.GaussianBlur(q,(0,0),s)
        return cv2.GaussianBlur(img*q[...,None],(0,0),s)/np.maximum(d,1e-4)[...,None],d
    fa,da=nc(rgb,an,9);fb,_=nc(nueva,m,9)
    k=np.clip(da/.04,0,1)[...,None]*igual
    Y3=np.array([.3,.59,.11],np.float32);g_=np.clip((fa@Y3+4)/np.maximum(fb@Y3,1),.82,1.3)
    nueva=np.clip(nueva*(1+(g_-1)*k[...,0]*m)[...,None],0,255)
    # un parche rojo rodeado solo de tela (sin piel al lado) vuelve a ser tela
    rm=(w[...,0]>.25).astype(np.uint8);n,lb=cv2.connectedComponents(cv2.erode(rm,np.ones((5,5))))
    for _ in range(4):
        d_=cv2.dilate(lb.astype(np.float32),np.ones((3,3)));lb=np.where((lb==0)&(rm>0),d_,lb).astype(np.int32)
    piel_al=((w[...,0]<.1)&(al>250)&(sat>.2)&(r>90));tela_al=((w[...,0]<.1)&(al>250)&(rgb.max(-1)<50))
    t=np.zeros(al.shape,np.float32)
    for c in range(1,n):
        m=(lb==c).astype(np.uint8);an=(cv2.dilate(m,np.ones((9,9)))>0)&(m==0)
        ns=(an&piel_al).sum();nt=(an&tela_al).sum()
        if nt>6 and ns<.3*(ns+nt):t[cv2.dilate(m,np.ones((5,5)))>0]=1
    t=cv2.GaussianBlur(t,(0,0),.8)[...,None]
    negra=np.clip(8+L*.14,8,30)[...,None]*np.array([1.05,1.,1.],np.float32)
    nueva=nueva*(1-t)+negra*t;w=np.maximum(w,t*(w>.05))
    u[...,:3]=(rgb*(1-w)+nueva*w).round().clip(0,255).astype(np.uint8)
    return pre(u).astype(np.float32)
