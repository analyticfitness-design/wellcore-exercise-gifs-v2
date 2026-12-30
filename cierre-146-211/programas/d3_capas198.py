import sys,numpy as np,cv2
from PIL import Image
import d3_198 as m
from d3_lib import *
M=m.prepara();d=float(sys.argv[1])
o,(lej,sh,bra,cru)=m.cuadro(M,d,.5)
S=[]
for l in (M['torso'],lej,sh,bra,cru):
    f=m.fin(l);im=Image.fromarray(f);bg=Image.new('RGBA',im.size,(150,200,150,255));bg.alpha_composite(im);S.append(bg.convert('RGB').crop((0,150,560,620)))
G=Image.new('RGB',(1680,940))
for i,s in enumerate(S):G.paste(s,(i%3*560,i//3*470))
G.save('v/d3_capas.jpg',quality=92)
