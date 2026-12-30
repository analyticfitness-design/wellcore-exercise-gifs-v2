# 104 H: la cabeza se sale por arriba en los cuadros altos. Se completa con la cabeza de la misma toma (cuadros donde cabe) y se baja toda la escena.
import numpy as np,cv2
from PIL import Image
im=Image.open('m/fondos-de-pecho-con-lastre.webp');F=[];dur=[]
for i in range(im.n_frames):
    im.seek(i);im.load();a=np.array(im.convert('RGBA'),np.float32);a[...,:3]*=a[...,3:]/255;F.append(a);dur.append(im.info.get('duration',0))
H,W=F[0].shape[:2];N=len(F);E=120
def gris(f): return (f[...,:3].mean(2)).astype(np.float32)
def top(f): return np.where(f[...,3]>60)[0].min()
cortados=[i for i in range(N) if top(F[i])<=1]
buenos=[i for i in range(N) if top(F[i])>=10]
print('cortados',cortados)
out=[]
for i,f in enumerate(F):
    ext=np.zeros((H+E,W,4),np.float32);ext[E:]=f
    if i in cortados:
        mejor=None
        for j in buenos:
            t=top(F[j])
            if t>60: continue
            # cara y barba del cuadro bueno, buscada en el cortado
            ys,xs=np.where(F[j][t:t+40,:,3]>200);cx=int(xs.mean());x0,x1,y0,y1=cx-55,cx+55,t+55,t+140
            T=gris(F[j])[y0:y1,x0:x1];g=np.pad(gris(f),((E,0),(0,0)))
            R=cv2.matchTemplate(g[E:E+260,x0-90:x1+90],T,cv2.TM_SQDIFF_NORMED);mn,_,loc,_=cv2.minMaxLoc(R)
            dx,dy=loc[0]-90,loc[1]-y0
            if mejor is None or mn<mejor[0]: mejor=(mn,j,dx,dy,t,cx)
        mn,j,dx,dy,t,cx=mejor
        cab=cv2.warpAffine(F[j],np.float32([[1,0,dx],[0,1,dy+E]]),(W,H+E))
        # la cabeza nueva manda arriba del borde viejo y se funde en las 14 filas siguientes
        Y,X=np.mgrid[:H+E,:W].astype(np.float32);w=np.clip((E+16-Y)/14,0,1)*np.clip((95-np.abs(X-(cx+dx)))/10,0,1)
        ext=ext*(1-w[...,None])+cab*w[...,None]
        print(i,'<-',j,'d',dx,dy,'err',round(float(mn),3),'alto de la cabeza nueva',top(ext)-E)
    out.append(ext)
alto=min(top(o) for o in out)
corte=max(0,alto-18)
esc=H/(H+E-corte)
for k,o in enumerate(out):
    M=np.float32([[esc,0,W*(1-esc)/2],[0,esc,-corte*esc]]);z=cv2.warpAffine(o,M,(W,H),flags=cv2.INTER_AREA);z=z.clip(0,255)
    al=z[...,3:];rgb=np.where(al>0,z[...,:3]*255/np.maximum(al,1),0).clip(0,255)
    out[k]=Image.fromarray(np.dstack([rgb,al]).astype(np.uint8),'RGBA')
print('escala',round(esc,3),'tope final',min(np.where(np.array(o)[...,3]>60)[0].min() for o in out))
out[0].save('r81/fondos-de-pecho-con-lastre.webp',save_all=True,append_images=out[1:],duration=dur,loop=0,quality=88,method=6)
