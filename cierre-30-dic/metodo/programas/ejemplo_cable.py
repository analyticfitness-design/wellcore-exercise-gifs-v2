"""jalón: completa el cable en los cuadros donde falta y quita restos claros del piso"""
import numpy as np
from PIL import Image, ImageSequence, ImageDraw
P='/root/w/t3/g11/w/jalon-agarre-neutro-en-polea-mujer.webp'
F,D=[],[]
for f in ImageSequence.Iterator(Image.open(P)): F.append(np.array(f.convert('RGBA')));D.append(f.info.get('duration',125))
out=[];q=0
for i,a in enumerate(F):
    a=a.copy();rgb=a[...,:3].astype(float);lum=rgb@[0.299,0.587,0.114];sat=(rgb.max(-1)-rgb.min(-1))/np.maximum(rgb.max(-1),1)
    z=np.zeros(lum.shape,bool);z[845:900,620:790]=True
    yy,xx=np.mgrid[0:a.shape[0],0:a.shape[1]]
    bajo=(xx>=630)&(xx<=745)&(yy<=905)&(yy>np.where(xx<706,880-(xx-640)*28/66,852+(xx-706)*.25)+3)
    m=(z&(sat<.15)&(lum>185)|bajo&(sat<.2)&(lum>125))&(a[...,3]>0);a[...,3][m]=0;q+=int(m.sum())
    im=Image.fromarray(a,'RGBA')
    if i in (28,29,30,31,0,1):
        al=a[0:130,505:556,3]>200;ys,xs=np.where(al)
        top=ys.min();x=505+xs[ys<=top+3].mean()
        S=4;c=Image.new('RGBA',(im.width*S,im.height*S),(0,0,0,0))
        ImageDraw.Draw(c).line([(x*S,(top+7)*S),(603*S,82*S)],fill=(28,27,30,255),width=int(3.4*S))
        c=c.resize(im.size,Image.LANCZOS);c.alpha_composite(im);im=c
        print(i,'cable desde',int(x),int(top))
    out.append(im)
out[0].save(P,save_all=True,append_images=out[1:],duration=D,loop=0,quality=92,method=4)
print('restos quitados',q)

# rayitas que parpadean en el marco: hueco suelto en una pieza quieta se rellena con la mediana de los demás cuadros
F=[];D=[]
for f in ImageSequence.Iterator(Image.open(P)): F.append(np.array(f.convert('RGBA')));D.append(f.info.get('duration',125))
T=np.stack(F);op=T[...,3]>200
z=np.zeros(op.shape[1:],bool);z[100:400,595:834]=True;z[700:900,640:834]=True
quieto=(op.mean(0)>=.75)&z
med=np.median(T[::2].astype(np.float32),axis=0)
n=0
for i in range(len(F)):
    m=quieto&(T[i,...,3]<200);n+=int(m.sum())
    F[i][m]=med[m].clip(0,255).astype(np.uint8);F[i][...,3][m]=np.maximum(F[i][...,3][m],230)
g=[Image.fromarray(a,'RGBA') for a in F]
g[0].save(P,save_all=True,append_images=g[1:],duration=D,loop=0,quality=92,method=4)
print('huecos sueltos rellenados',n)
