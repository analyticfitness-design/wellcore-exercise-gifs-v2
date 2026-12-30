from comun import *
from pintar import pintar
import cfg140 as C
P=[np.load(f'prep/140-mujer-{i}.npy') for i in range(1,6)]
Q=[pintar(p,C.ROJO[i+1],C.ANGS,C.BORDE) for i,p in enumerate(P)]
S=Image.new('RGB',(5*560,480),(200,0,200))
for i,q in enumerate(Q):
    m=cv2.warpAffine(C.mbarra(),C.mat(i),(560,752))
    v=sobre(des(q)).copy(); cont=cv2.morphologyEx((m>.5).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((2,2),np.uint8))>0; v[cont]=[0,120,255]
    S.paste(Image.fromarray(v[120:600]),(i*560,0))
S.save('prep/rojo-140.png')
