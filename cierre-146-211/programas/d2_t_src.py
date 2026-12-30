import numpy as np
from PIL import Image
import d2_fh as F
from b5_com import *
g,z=F.fuentes()
lz=mv=None
from d2_fm import mv
a=des(mv(z,F.MZ));c=des(F.cuerpo())
def p(x):
    im=Image.fromarray(x.round().clip(0,255).astype(np.uint8),'RGBA')
    q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im);return q.convert('RGB')
# coordenadas sin escala final
G=Image.new('RGB',(1000,500),'white')
for i,x in enumerate((a,c)):G.paste(p(x).crop((250,370,380,500)).resize((500,500),Image.NEAREST),(500*i,0))
G.save('v/d2_t_src.png')
