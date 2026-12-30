import time,numpy as np
from reparar import *;from pose import *;from a3_vfi import medio
F,_=leer('g/giro-ruso-sentado-en-bosu-mujer.webp');F=verde(F)
t=time.time();o=[]
for a in (12,16,18,20):o+=[F[a],des(medio(pre(F[a]),pre(F[a+1]),.5)),F[a+1]]
print(time.time()-t);guardar(np.stack(o),80,'va3/t.webp')
