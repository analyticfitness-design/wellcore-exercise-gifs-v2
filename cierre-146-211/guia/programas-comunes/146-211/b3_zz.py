# amplia la persona separada sobre magenta: b3_zz.py h|m cuadro x0 y0 x1 y1 ...
import sys,numpy as np;from PIL import Image
from b3_w import *
q=sys.argv[1];c=D[q];F,_=leer(f"g/{c['src']}.webp");L=[]
A=sys.argv[2:]
for i in range(0,len(A),5):
    k,x0,y0,x1,y1=[int(v) for v in A[i:i+5]];g=separa(F[k],c,k);a=g[...,3:]/255;im=(g[...,:3]*a+np.array([255,0,255])*(1-a)).clip(0,255).astype(np.uint8)
    t=Image.fromarray(im[y0:y1,x0:x1]);t=t.resize((int(t.width*700/t.height),700),3);L.append(t)
G=Image.new('RGB',(sum(t.width for t in L),700));X=0
for t in L:G.paste(t,(X,0));X+=t.width
G.save(f'v/b3_w8_{q}.jpg',quality=92)
