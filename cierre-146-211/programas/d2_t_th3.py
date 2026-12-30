import numpy as np
from PIL import Image
src=open('d2_sq4.py').read().split("\nif __name__")[0]
exec(src)
k=31
q,u_,env,resp,v=plan(k);o,s=piernas_q(round(q,2))
d=np.array([np.interp(s,range(len(TRK)),[t_[c] for t_ in TRK]) for c in (0,1)])
u,br=arriba();T=ESC.copy();T[:,2]+=.92*np.array((DX+d[0],DY0+d[1]),np.float32);f=hondo(d);T[1,2]+=DELTA*f
u2=warp(u,T);br2=warp(br,T);o2=bajar(warp(aductor(cintura(o,d),s,v),ESC),d,f)
def p(x):
    im=Image.fromarray(fin(x),'RGBA');q_=Image.new('RGBA',im.size,(225,222,215,255));q_.alpha_composite(im);return q_.convert('RGB').crop((165,445,215,485)).resize((500,400),Image.NEAREST)
G=Image.new('RGB',(1510,400),'magenta')
for i,x in enumerate((u2,br2,o2)):G.paste(p(x),(505*i,0))
G.save('v/d2_t_th.png')
print(d,f,s)
