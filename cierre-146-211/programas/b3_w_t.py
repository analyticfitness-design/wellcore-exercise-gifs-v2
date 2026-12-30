import time,numpy as np,cv2
from b3_w import *; from a3_vfi import medio; from pose import pre,des; from fluir import entre2; from PIL import Image
c=D['h'];F,_=leer(f"g/{c['src']}.webp");A=pre(separa(F[41],c,41));B=pre(separa(F[46],c,46))
t=time.time();m=medio(A,B,.5);print('rife',time.time()-t)
t=time.time();m2=entre2(A,B,.5);print('flow',time.time()-t)
def sh(p):a=p[...,3:]/255;return (p[...,:3]+np.array([255,0,255])*(1-a)).clip(0,255).astype(np.uint8)
Image.fromarray(np.hstack([sh(A),sh(m),sh(m2),sh(B)])).crop((0,0,2240,400)).save('v/b3_w12.jpg',quality=92)
