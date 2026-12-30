import numpy as np
from reparar import leer,guardar
p='rE/crunch-abdominal-en-maquina-total-mujer.webp'
F,D=leer(p);G=F.astype(np.float32);r,g,b=G[...,0],G[...,1],G[...,2]
w=np.clip((r-g-74)/40,0,1)*(r>100)
G[...,0]=np.clip(r*(1+.03*w),0,255);G[...,1]=g*(1-.42*w);G[...,2]=b*(1-.3*w)
guardar(G.round().astype(np.uint8),D,p,92);print('ok')
