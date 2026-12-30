import sys,numpy as np,cv2
from PIL import Image
import d3_197 as m
from d3_lib import *
q=sys.argv[1];c,M=m.prepara(q);c.setdefault('codo',1);c.setdefault('rod',1);m.config_metas(c)
Hx,T,Sn,Sf,Wn,Wf,rot=m.metas(c,0.)
pf=M['pf'].pinta(m.mueve(c,M,'pf','Wf',Hx,T,Sf));pn=M['pn'].pinta(m.mueve(c,M,'pn','Wn',Hx,T,Sf))
t=M['body'].pinta(m.mueve(c,M,'body','W',Hx,T,Sf))
S=[]
for l in (t,pn,pf):
    f=m.fin(c,l);im=Image.fromarray(f).crop((330,200,460,360)).resize((520,640),3);bg=Image.new('RGBA',im.size,(150,200,150,255));bg.alpha_composite(im);S.append(bg.convert('RGB'))
G=Image.new('RGB',(1570,640))
for i,s in enumerate(S):G.paste(s,(i*525,0))
G.save('v/d3_capas.jpg',quality=92)
