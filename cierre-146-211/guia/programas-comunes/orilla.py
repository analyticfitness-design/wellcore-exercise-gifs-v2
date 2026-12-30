"""Quita el filo blanco que se ve sobre fondo oscuro: el borde toma el color de adentro y se suaviza hacia adentro."""
import numpy as np,cv2
from scipy import ndimage as nd
def orilla(f,r=2,sube=14):
    a=f[...,3];s=(a>200).astype(np.uint8);d=cv2.erode(s,np.ones((2*r+1,)*2,np.uint8))>0
    # lo delgado (barra, cintas) no tiene interior: se deja quieto
    ab=cv2.dilate(d.astype(np.uint8),np.ones((2*r+3,)*2,np.uint8))>0;_,(y,x)=nd.distance_transform_edt(~d,return_indices=True);c=f[...,:3][y,x].astype(np.int16);o=f.copy()
    L=f[...,:3].astype(np.int16).sum(-1)/3;M=c.sum(-1)/3;q=(a>0)&~d&ab&(L>M+sube);o[...,:3][q]=c[q].astype(np.uint8)
    g=cv2.GaussianBlur((a/255.).astype(np.float32),(0,0),.8);n=np.clip((g-.42)/.5,0,1)*255;w=ab|(a==0);o[...,3]=np.where(w,np.minimum(n,255),a).astype(np.uint8);v=o[...,3]>a;o[...,3][v]=a[v];return o
def todas(F): 
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as X: return list(X.map(orilla,F))
