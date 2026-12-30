import sys,numpy as np
from PIL import Image
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
S=[]
for k in (0,20,24,28,57):
    d_=cuadro(k)
    im=Image.fromarray(d_,'RGBA');q_=Image.new('RGBA',im.size,(225,222,215,255));q_.alpha_composite(im);q_=q_.convert('RGB')
    S.append(q_.crop((130,120,430,720)).resize((450,900),Image.LANCZOS))
G=Image.new('RGB',(2270,900),'magenta')
for i,x in enumerate(S):G.paste(x,(455*i,0))
G.save('v/d2_t_w2.png')
