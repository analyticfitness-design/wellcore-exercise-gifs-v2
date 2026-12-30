import sys,numpy as np,cv2;from PIL import Image
from reparar import leer
for s in ['y-t-w-boca-abajo-en-banco-inclinado','y-t-w-boca-abajo-en-banco-inclinado-mujer']:
    F,D=leer(f'g/{s}.webp');print(s,F.shape,D[:3])
    A=F[39:49].astype(float);A[...,:3]*=A[...,3:]/255
    d=(A.max(0)-A.min(0)).max(-1);
    g=F[42].astype(float);bg=np.array([120,190,120.]);g=g[...,:3]*g[...,3:]/255+bg*(1-g[...,3:]/255)
    g[d>30]=g[d>30]*.4+np.array([255,0,255])*.6
    Image.fromarray(g.astype(np.uint8)).save(f'v/b3_w_{len(s)}.png')
