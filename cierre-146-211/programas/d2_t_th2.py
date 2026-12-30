import numpy as np
from PIL import Image
src=open('d2_sq4.py').read().split("\nif __name__")[0]
exec(src)
S=[]
for k in (31,70):
    r=cuadro(k)
    im=Image.fromarray(r,'RGBA');q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im);S.append(q.convert('RGB').crop((150,430,230,530)).resize((400,500),Image.LANCZOS))
G=Image.new('RGB',(805,500),'magenta')
for i,x in enumerate(S):G.paste(x,(405*i,0))
G.save('v/d2_t_th.png')
