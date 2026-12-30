"""vfi.py: momento intermedio con RIFE 4.6 (programa libre de interpolación, corre en el procesador). Se pasa dos veces, sobre fondo claro y oscuro, y de la diferencia sale la transparencia."""
import numpy as np,cv2
from PIL import Image
_R=None
def R():
    global _R
    if _R is None:
        from rife_ncnn_vulkan_python import Rife
        _R=Rife(gpuid=0,model='rife-v4.6',num_threads=2)
    return _R
def _f(p,g):return Image.fromarray((p[...,:3]+g*(1-p[...,3:]/255)).clip(0,255).round().astype(np.uint8))
def medio(A,B,t):
    if t<=.02:return A
    if t>=.98:return B
    o=[np.asarray(R().process(_f(A,g),_f(B,g),timestep=float(t))).astype(np.float32) for g in(60,215)]
    a=(255-(o[1]-o[0]).mean(-1)*255/155).clip(0,255);u=np.maximum(A[...,3],B[...,3]);d=np.minimum(A[...,3],B[...,3])
    a=np.where(a<10,0,np.where(a>246,255,a));c=(o[0]-60*(1-a[...,None]/255)).clip(0,255)
    a=np.where(cv2.erode((d>250).astype(np.uint8),np.ones((3,3)))>0,255,a);c=(o[0]-60*(1-a[...,None]/255)).clip(0,255)
    c2=(o[1]-215*(1-a[...,None]/255)).clip(0,255);c=np.minimum((c+c2)/2,a[...,None]);return np.dstack([c,a]).astype(np.float32)
