import sys,numpy as np
from PIL import Image
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
S=[]
for k in (26,27,28,95,96,97):
    d_=cuadro(k)
    im=Image.fromarray(d_,'RGBA');q_=Image.new('RGBA',im.size,(225,222,215,255));q_.alpha_composite(im);q_=q_.convert('RGB')
    q,u_,env,resp,v=plan(k);s=float(np.interp(round(q,2),range(len(L)),L));dy=float(np.interp(s,range(len(TRK)),[t_[1] for t_ in TRK]))
    print(k,s,dy)
    y0=int(300+.92*(dy+216))
    S.append(q_.crop((170,y0-50,420,y0+120)).resize((375,255),Image.BICUBIC))
G=Image.new('RGB',(2280,255),'magenta')
for i,x in enumerate(S):G.paste(x,(380*i,0))
G.save('v/d2_t_w5.png')
