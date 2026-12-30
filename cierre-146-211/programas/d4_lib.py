import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
def cargar(s,f=0,W=560):
    """cuadro f de g/s.webp o ruta -> RGBA uint8 en ancho 560"""
    p=s if '/' in s else f'/home/user/w/g/{s}.webp'
    im=Image.open(p);im.seek(f%getattr(im,'n_frames',1));x=im.convert('RGBA')
    if x.width!=W:x=x.resize((W,round(x.height*W/x.width)),Image.LANCZOS)
    return np.array(x)
def pm(a):
    a=a.astype(np.float32);a[...,:3]*=a[...,3:]/255.;return a
def unpm(z):
    a=z[...,3:];return np.dstack([(z[...,:3]*255/np.maximum(a,1e-3)).clip(0,255),a.clip(0,255)]).round().astype(np.uint8)
def over(B,F):
    """premultiplicados: F sobre B"""
    return F+B*(1-F[...,3:]/255.)
def ver(a,out,x0=0,y0=0,x1=560,y1=752,k=2.5,paso=20,bg=(120,190,120)):
    im=Image.fromarray(a) if isinstance(a,np.ndarray) else a
    c=im.crop((x0,y0,x1,y1)).resize((int((x1-x0)*k),int((y1-y0)*k)),Image.LANCZOS)
    q=Image.new('RGBA',c.size,bg+(255,));q.alpha_composite(c);o=Image.new('RGBA',c.size,(0,0,0,0));d=ImageDraw.Draw(o)
    for v in range((x0//paso+1)*paso,x1,paso):
        X=(v-x0)*k;d.line([(X,0),(X,q.height)],fill=(0,0,255,70));d.text((X+1,1),str(v),fill=(0,0,120,255))
    for v in range((y0//paso+1)*paso,y1,paso):
        Y=(v-y0)*k;d.line([(0,Y),(q.width,Y)],fill=(0,0,255,70));d.text((1,Y),str(v),fill=(0,0,120,255))
    q.alpha_composite(o);q.convert('RGB').save(out,quality=92)
def polig(shape,pts,blur=0.6,ss=4):
    H,W=shape[:2];m=np.zeros((H*ss,W*ss),np.uint8)
    cv2.fillPoly(m,[np.round(np.array(pts,float)*ss).astype(np.int32)],255)
    m=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    if blur:m=cv2.GaussianBlur(m,(0,0),blur)
    return m
