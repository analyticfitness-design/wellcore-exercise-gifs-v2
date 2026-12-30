import numpy as np,cv2,sys
from PIL import Image
from reparar import leer,verde
for q,s in (('h','flexion-estandar'),('m','flexion-estandar-mujer')):
    F,_=leer(f'g/{s}.webp');f=verde(F[0][None])[0]
    Image.fromarray(f).save(f'v/b2_base_{q}.png')
    r=f.astype(float);red=np.clip((r[...,0]-r[...,1]-np.maximum(38,r[...,0]*.36))/28,0,1)
    Image.fromarray((red*255*(f[...,3]>100)).astype(np.uint8)).save(f'v/b2_red_{q}.png')
