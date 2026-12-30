import numpy as np,cv2
from PIL import Image
from reparar import leer
F,D=leer('t5/crunch-abdominal-en-maquina-total-mujer.webp')
for i in (0,10,29,31,34,45):
    f=F[i].astype(int);c=f[...,:3];a=f[...,3]
    br=(c.min(2)>150)&(a>60)&((c.max(2)-c.min(2))<60)
    br[:440]=0;br[620:]=0;br[:,:200]=0;br[:,360:]=0
    n,l,s,cen=cv2.connectedComponentsWithStats(br.astype(np.uint8),8)
    print(i,br.sum(),[(tuple(cen[j].astype(int)),int(s[j,4])) for j in range(1,n) if s[j,4]>12])
m=np.zeros((752,560,3),np.uint8)
f=F[31];al=f[...,3:]/255.;q=(f[...,:3]*al+np.array([255,0,255])*(1-al)).astype(np.uint8)
br=(f[...,:3].astype(int).min(2)>150)&(f[...,3]>60)
q[br]=(0,255,0)
Image.fromarray(q[440:620,200:360]).resize((960,1080),0).save('v/c2_cm_w.png')
