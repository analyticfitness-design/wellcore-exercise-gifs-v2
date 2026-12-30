"""d1: vacuum sentado mujer, solo limpieza (franja de la axila y restos bajo el menton) sobre los cuadros ya armados.
python3 d1_vac.py [foto]"""
import sys,numpy as np,cv2
from PIL import Image
from scipy.interpolate import PchipInterpolator
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
im=Image.open('t5/vacuum-sentado-mujer.webp');F=[];D=[]
for i in range(im.n_frames):im.seek(i);F.append(np.array(im.convert('RGBA')));D.append(im.info['duration'])
# ---- 1. axila: borde entre el costado y el brazo
ye=[183,188,200,215,225,235,245,250,260,270,280,290,297,303]
xe=[349.5,348.5,347.5,346.5,347.5,349,349,348.5,347,345,342.5,340,338,336.5]
E=PchipInterpolator(ye,xe)(np.clip(np.arange(H),ye[0],ye[-1])).astype(np.float32)
C=360.
recta_x=(X-C+E[:,None]).astype(np.float32)        # fila corrida: el borde queda vertical en x=C
vuelta_x=(X+C-E[:,None]).astype(np.float32)
def limpia_axila(f):
    r=cv2.remap(f.astype(np.float32),recta_x,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    sub=r[150:340,int(C)-30:int(C)+30,:3]
    from scipy.ndimage import median_filter,gaussian_filter1d
    m=median_filter(sub,size=(21,1,1),mode='nearest')
    m=gaussian_filter1d(m,4.5,axis=0,mode='nearest');m=gaussian_filter1d(m,.8,axis=1,mode='nearest')
    s=r.copy();s[150:340,int(C)-30:int(C)+30,:3]=m
    back=cv2.remap(s,vuelta_x,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    d=X-E[:,None]
    w=np.clip((d+7.5)/3.5,0,1)*np.clip((10.5-d)/4,0,1)*np.clip((Y-187)/8,0,1)*np.clip((299-Y)/7,0,1)
    w=cv2.GaussianBlur(w.astype(np.float32),(0,0),.8)*(f[...,3]>250)
    # sombra limpia en el pliegue, para que el brazo quede separado del costado
    sombra=np.exp(-((d+.3)/1.9)**2)*.15*np.clip((Y-192)/14,0,1)*np.clip((296-Y)/10,0,1)
    g=np.random.default_rng(5).normal(size=(H,W)).astype(np.float32);g=cv2.GaussianBlur(g,(0,0),.7)*3.2
    n=(back[...,:3]+g[...,None])*(1-sombra[...,None]*np.array([.8,1.0,1.1],np.float32))
    o=f.copy();o[...,:3]=np.clip(f[...,:3]*(1-w[...,None])+n*w[...,None],0,255).round().astype(np.uint8);return o
# ---- 2. menton: contorno seguido del cuello
yn=[141,145,149,152.5,155.5,160,166,173,178]
xn=[309.6,311.4,314.2,317.2,319.6,322.0,325.0,328.6,331.0]
N=PchipInterpolator(yn,xn)(np.clip(np.arange(H),yn[0],yn[-1])).astype(np.float32)
def limpia_menton(f):
    zona=(Y>=141.5)&(Y<=170)&(X>285)&(X<N[:,None]+9)
    dentro=np.clip(X-N[:,None]+.5,0,1)
    a=f[...,3].astype(np.float32)
    falta=(zona&(dentro>0)&(a<250)).astype(np.uint8)
    # piel del cuello tomada hacia adentro, en la franja del contorno (quita el filo punteado)
    src=cv2.warpAffine(f,np.float32([[1,0,-5],[0,1,0]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[...,:3].astype(np.float32)
    w=(np.clip((N[:,None]+6-X)/2.5,0,1)*zona*np.clip((Y-149)/3,0,1)*(src.max(-1)>70))[...,None]
    w=np.maximum(w,falta[...,None])
    rgb=np.clip(f[...,:3]*(1-w)+src*w,0,255).round().astype(np.uint8)
    na=np.where(zona,np.maximum(a*(dentro>0),falta*255.)*dentro,a)
    # solo se rellena hasta 6 px dentro del contorno
    na=np.where(zona&(X>N[:,None]+6),a,na)
    o=f.copy();o[...,:3]=rgb;o[...,3]=np.clip(na,0,255).round().astype(np.uint8);return o
def arregla(f):return limpia_menton(limpia_axila(f))
if len(sys.argv)>1:
    O=[arregla(F[i]) for i in (0,55)]
    S=np.hstack([(q[...,:3]*(q[...,3:]/255.)+np.array((150,200,150))*(1-q[...,3:]/255.)).astype(np.uint8) for q in (F[0],O[0],O[1])])
    Image.fromarray(S).save('v/d1_vac_foto.png')
    Image.fromarray(O[0]).save('v/d1_vac_f0.png')
else:
    from multiprocessing import Pool
    with Pool(4) as p:O=p.map(arregla,F)
    L=[Image.fromarray(o) for o in O]
    L[0].save('rP/vacuum-sentado-mujer.webp',save_all=True,append_images=L[1:],duration=D,loop=0,quality=90,method=4,disposal=2);print('ok',len(L),sum(D))
