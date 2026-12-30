import numpy as np
from PIL import Image
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
S=[];
for k in (96,27):
    q=round(plan(k)[0],2);a=int(np.floor(q+1e-6))
    o,s=piernas_q(q)
    print(k,q,L[a],L[a+1],q-a)
    for x in (piernas(L[a]),o,piernas(L[a+1])):
        al=x[...,3];g=np.dstack([al]*3).astype(np.uint8)
        rgb=x[...,:3]+ (255-al[...,None])*np.array([225,222,215])/255
        S.append(Image.fromarray(np.hstack([rgb[300:520,300:460].clip(0,255).astype(np.uint8),g[300:520,300:460]])).resize((640,440)))
G=Image.new('RGB',(1945,885),'magenta')
for i,x in enumerate(S):G.paste(x,(650*(i%3),445*(i//3)))
G.save('v/d2_t_q.png')
