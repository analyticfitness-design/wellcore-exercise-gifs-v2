"""marco de puerta de madera en 2x (premultiplicado). boca=(x0,y0,x1,y1) hueco interior en coords mundo;
g = ancho de la moldura; vp = punto de fuga; prof = cuanto se ve el canto interior"""
import numpy as np,cv2
from d4_rig import OW,OH,SS,GX,GY,W,H

def _madera(vert,base,semilla):
    r=np.random.default_rng(semilla)
    h,w=OH,OW
    if vert:
        n=cv2.resize(r.random((26,w//2)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
        m=cv2.resize(r.random((9,w//9)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
    else:
        n=cv2.resize(r.random((h//2,26)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
        m=cv2.resize(r.random((h//9,9)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
    fino=cv2.GaussianBlur(r.random((h,w)).astype(np.float32),(0,0),.7)
    t=1+.30*(n-.5)+.20*(m-.5)+.10*(fino-.5)
    return np.clip(np.array(base,np.float32)*t[...,None],0,255)

def _pol(pts,ss=2):
    m=np.zeros((OH*ss,OW*ss),np.uint8)
    cv2.fillPoly(m,[np.round(np.array(pts,float)*SS*ss*16).astype(np.int32)],255,cv2.LINE_AA,4)
    return cv2.resize(m,(OW,OH),interpolation=cv2.INTER_AREA).astype(np.float32)/255

def marco(boca=(112,64,397,712),g=40,vp=(300,330),prof=.075,base=(156,112,76),arriba=None):
    x0,y0,x1,y1=boca;gt=arriba or g
    V=_madera(True,base,3);Hm=_madera(False,base,4)
    rgb=np.zeros((OH,OW,3),np.float32);a=np.zeros((OH,OW),np.float32)
    def pinta(pts,tex,mult):
        m=_pol(pts);mm=m[...,None]
        rgb[:]=rgb*(1-mm)+np.clip(tex*mult,0,255)*mm
        a[:]=np.maximum(a,m)
    def atras(x,y):return (x+(vp[0]-x)*prof,y+(vp[1]-y)*prof)
    # umbral
    pinta([(x0,y1),(x1,y1),atras(x1,y1),atras(x0,y1)],Hm,1.06)
    pinta([(x0,y1),(x1,y1),(x1,y1+7),(x0,y1+7)],Hm,.72)
    # cantos interiores
    if vp[0]>x0:pinta([(x0,y0),atras(x0,y0),atras(x0,y1),(x0,y1)],V,.60)
    if vp[0]<x1:pinta([(x1,y0),atras(x1,y0),atras(x1,y1),(x1,y1)],V,.60)
    pinta([(x0,y0),(x1,y0),atras(x1,y0),atras(x0,y0)],Hm,.52)
    # frente: jambas y dintel a inglete
    ox0,ox1,oy=x0-g,x1+g,y0-gt
    pinta([(ox0,oy),(x0,y0),(x0,y1+7),(ox0,y1+7)],V,1.0)
    pinta([(ox1,oy),(x1,y0),(x1,y1+7),(ox1,y1+7)],V,.95)
    pinta([(ox0,oy),(ox1,oy),(x1,y0),(x0,y0)],Hm,1.04)
    # molduras: lineas de luz y sombra
    def linea(pts,color,ancho,alfa):
        m=np.zeros((OH,OW),np.uint8)
        cv2.polylines(m,[np.round(np.array(pts,float)*SS*16).astype(np.int32)],False,255,max(int(ancho*SS),1),cv2.LINE_AA,4)
        mm=(cv2.GaussianBlur(m,(0,0),.6).astype(np.float32)/255*alfa*a)[...,None]
        rgb[:]=rgb*(1-mm)+np.array(color,np.float32)*mm
    claro=(235,196,150);osc=(52,32,20)
    for d,c,an,al in ((1.5,claro,2,.75),(g*.24,osc,2,.65),(g*.24+2,claro,1.2,.45),(g*.70,osc,2.4,.6),(g*.70+2.4,claro,1.2,.5),(g-1.2,osc,2,.7)):
        e=d*gt/g
        linea([(ox0+d,y1+7),(ox0+d,oy+e),(ox1-d,oy+e),(ox1-d,y1+7)],c,an,al)
    for p,q in (((ox0,oy),(x0,y0)),((ox1,oy),(x1,y0))):linea([p,q],osc,1.2,.8)
    linea([(x0,y1+.5),(x1,y1+.5)],claro,1.6,.55)
    # luz general: arriba mas claro, abajo algo mas oscuro
    l=(1.10-.22*np.clip((GY-oy)/(y1-oy),0,1))[...,None]
    rgb[:]=np.clip(rgb*l,0,255)
    A=a*255
    return np.dstack([rgb*a[...,None],A]).astype(np.float32)

def sombrea(puerta,capa,dx=7,dy=6,blur=5,f=.5):
    """sombra de contacto de 'capa' (2x premultiplicada) sobre la puerta"""
    s=capa[...,3]/255.
    M=np.float32([[1,0,dx*SS],[0,1,dy*SS]])
    s=cv2.GaussianBlur(cv2.warpAffine(s,M,(OW,OH)),(0,0),blur*SS)
    o=puerta.copy();o[...,:3]*=(1-f*s)[...,None];return o
