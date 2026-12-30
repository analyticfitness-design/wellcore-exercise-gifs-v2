from comun import *
from pintar import pintar
import rojo101
P=[np.load(f'prep/101-mujer-{i}.npy') for i in range(1,6)]
Q=[pintar(p,rojo101.ROJO[i+1],[-20,22]) for i,p in enumerate(P)]
ims=[Image.fromarray(sobre(des(q))[330:500,160:400]).resize((720,510),Image.LANCZOS) for q in Q]
S=Image.new('RGB',(720*3+8,1024),(200,0,200))
for k,im in enumerate(ims): S.paste(im,((k%3)*724,(k//3)*514))
S.save('prep/rojo-101.png')
