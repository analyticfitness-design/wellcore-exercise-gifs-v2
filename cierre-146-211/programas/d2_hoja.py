"""hoja de cuadros compuestos npy (con encuadre): python3 d2_hoja.py salida dir i j k ..."""
import sys,numpy as np
from PIL import Image
from b5_com import *
from d2_mm import encuadra
S=[]
for i in map(int,sys.argv[3:]):
    o=fin(encuadra(np.load(f'{sys.argv[2]}/{i}.npy').astype(np.float32),i))
    x=Image.fromarray(o).convert('RGBA');q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x);S.append(q.convert('RGB').crop((100,0,460,752)))
G=Image.new('RGB',(360*6,752*((len(S)+5)//6)),(225,222,215))
for n,q in enumerate(S):G.paste(q,(360*(n%6),752*(n//6)))
G.save(sys.argv[1],quality=92)
