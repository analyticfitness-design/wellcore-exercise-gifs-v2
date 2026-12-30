import sys,numpy as np
from PIL import Image
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
from b5_com import *
k=24
q,u_,env,resp,v=plan(k)
o,s=piernas_q(round(q,2))
d=np.array([np.interp(s,range(len(TRK)),[t_[c] for t_ in TRK]) for c in (0,1)])
u,br=arriba()
T=ESC.copy();T[:,2]+=.92*np.array((DX+d[0],DY0+d[1]),np.float32)
u2=warp(u,T);br2=warp(br,T);o2=warp(aductor(o,s,v),ESC)
final=cuadro(k)
def p(x,pm=True):
    x=fin(x) if pm else x
    im=Image.fromarray(x,'RGBA') if x.dtype==np.uint8 else Image.fromarray(x.round().clip(0,255).astype(np.uint8),'RGBA')
    q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im);return q.convert('RGB').crop((220,240,360,380)).resize((560,560),Image.LANCZOS)
G=Image.new('RGB',(2260,560),'magenta')
for i,x in enumerate((p(u2),p(o2),p(sobre(o2,u2)),p(final,False))):G.paste(x,(565*i,0))
G.save('v/d2_t_lay.png')
print(s,d)
