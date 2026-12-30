import sys,numpy as np
from PIL import Image
_a=sys.argv;sys.argv=['x','none']
src=open('d2_sq3f.py').read().split("\nif __name__")[0];exec(src)
def show(p):
    x=Image.fromarray(des(p));q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x)
    return q.crop((190,280,300,380)).resize((440,400),Image.NEAREST).convert('RGB')
i=56;d=np.array(TRK[i][:2],float);u,br=arriba()
T=ESC.copy();T[:,2]+=.92*np.array((DX+d[0],DY0+d[1]),np.float32)
L=[show(warp(u,T)),show(warp(br,T)),show(warp(piernas(i),ESC)),show(compone(piernas(i),float(i),.9))]
g=Image.new('RGB',(1790,400),(255,0,255))
for k,q in enumerate(L):g.paste(q,(450*k,0))
g.save('v/d2_t6.png')
