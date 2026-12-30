import sys,numpy as np
from PIL import Image
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
S=[]
for k in (0,14,20,24,27):
    d_=cuadro(k)
    im=Image.fromarray(d_,'RGBA');q_=Image.new('RGBA',im.size,(225,222,215,255));q_.alpha_composite(im);q_=q_.convert('RGB')
    q,u_,env,resp,v=plan(k);s=float(np.interp(round(q,2),range(len(L)),L));dy=float(np.interp(s,range(len(TRK)),[t_[1] for t_ in TRK]))
    y0=int(300+.92*(dy+216))
    S.append(q_.crop((170,y0-60,400,y0+100)).resize((460,320),Image.BICUBIC))
G=Image.new('RGB',(2325,320),'magenta')
for i,x in enumerate(S):G.paste(x,(465*i,0))
G.save('v/d2_t_w4.png')
