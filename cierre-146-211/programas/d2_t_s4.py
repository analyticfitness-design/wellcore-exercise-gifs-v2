import sys,numpy as np
from PIL import Image
src=open('d2_sq4.py').read().split("\nif __name__")[0]
exec(src)
S=[]
for k in (24,28,32,57):
    d_=cuadro(k)
    im=Image.fromarray(d_,'RGBA');q_=Image.new('RGBA',im.size,(225,222,215,255));q_.alpha_composite(im);q_=q_.convert('RGB')
    S.append(q_.crop((110,250,450,720)).resize((510,705),Image.LANCZOS))
G=Image.new('RGB',(2075,705),'magenta')
for i,x in enumerate(S):G.paste(x,(520*i,0))
G.save('v/d2_t_s4.png')
