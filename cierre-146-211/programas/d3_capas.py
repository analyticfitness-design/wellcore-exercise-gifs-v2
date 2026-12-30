import sys,numpy as np,cv2
from PIL import Image
import d3_197 as m
from d3_lib import *
q=sys.argv[1];c,M=m.prepara(q);c.setdefault('codo',1);c.setdefault('rod',1);m.config_metas(c)
far,bod,hd,near=m.figura(c,M,1.0,.9)
S=[]
for l in (far,bod,hd,near):
    f=m.fin(c,l);im=Image.fromarray(f).crop((180,230,400,400)).resize((660,510),3);bg=Image.new('RGBA',im.size,(150,200,150,255));bg.alpha_composite(im);S.append(bg.convert('RGB'))
G=Image.new('RGB',(1320,1020))
for i,s in enumerate(S):G.paste(s,(i%2*660,i//2*510))
G.save('v/d3_capas.jpg',quality=92)
