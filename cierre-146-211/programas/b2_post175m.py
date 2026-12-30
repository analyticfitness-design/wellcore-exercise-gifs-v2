import numpy as np,cv2
from reparar import leer,guardar
p='rE/pallof-press-en-polea-mujer.webp'
F,D=leer(p);y,x=np.mgrid[:752,:560]
codos=(y>=236)&(y<=295)&(((x>=200)&(x<=278))|((x>=336)&(x<=420)))
lados=(y>=252)&(y<=322)&(x>=240)&(x<=390)
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13));k2=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
for f in F:
    a=f[...,3]
    for m,kk in ((codos,k),(lados,k2)):
        o=cv2.morphologyEx(a,cv2.MORPH_OPEN,kk);a[m]=np.minimum(a,o)[m]
guardar(F,D,p,92);print('ok')
