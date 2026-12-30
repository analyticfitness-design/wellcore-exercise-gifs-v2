import sys,numpy as np
from PIL import Image
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
S=[]
for k,box in ((20,(300,330,430,450)),(24,(300,370,430,490))):
    d_=cuadro(k)
    im=Image.fromarray(d_,'RGBA');q_=Image.new('RGBA',im.size,(225,222,215,255));q_.alpha_composite(im);q_=q_.convert('RGB')
    S.append(q_.crop(box).resize((650,600),Image.BICUBIC))
G=Image.new('RGB',(1310,600),'magenta')
for i,x in enumerate(S):G.paste(x,(660*i,0))
G.save('v/d2_t_w3.png')
