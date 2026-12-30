import sys,numpy as np
from PIL import Image
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
S=[]
for k in (0,20):
    q,u_,env,resp,v=plan(k);o,s=piernas_q(round(q,2))
    d=np.array([np.interp(s,range(len(TRK)),[t_[c] for t_ in TRK]) for c in (0,1)])
    u,br=arriba();T=ESC.copy();T[:,2]+=.92*np.array((DX+d[0],DY0+d[1]),np.float32)
    u2=warp(u,T);o2=warp(aductor(o,s,v),ESC)
    yy=270 if k==0 else 270+int(.92*(-135+216))
    def p(x):
        im=Image.fromarray(fin(x),'RGBA');q_=Image.new('RGBA',im.size,(225,222,215,255));q_.alpha_composite(im);return q_.convert('RGB').crop((200,yy,390,yy+120)).resize((760,480),Image.BICUBIC)
    S.append((p(u2),p(o2),p(sobre(o2,u2))))
    print(k,d,yy)
G=Image.new('RGB',(2290,965),'magenta')
for j,r in enumerate(S):
    for i,x in enumerate(r):G.paste(x,(765*i,485*j))
G.save('v/d2_t_w.png')
