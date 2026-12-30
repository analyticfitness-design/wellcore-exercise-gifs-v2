import numpy as np,sys
from PIL import Image
from b5_com import *
from d2_det import rojo_detalle
src=open('d2_hm.py').read().replace("from d2_piel import rojo_a_piel","from d2_det import rojo_detalle\ndef rojo_a_piel(p,z,s,*a,**k):return rojo_detalle(p,z,s,u0=.44,med=5,suave=.4)").split("\nif __name__")[0]
G={};exec(src,G)
a=G['comp'](60);b=np.load('/tmp/d2_h/60.npy').astype(np.float32)
L=[]
for p in (b,a):
    x=Image.fromarray(fin(p));q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x)
    L.append(q.crop((150,420,420,620)).resize((810,600),Image.LANCZOS).convert('RGB'))
g=Image.new('RGB',(1630,600),(255,0,255));g.paste(L[0],(0,0));g.paste(L[1],(820,0));g.save('v/d2_t5.jpg',quality=93)
