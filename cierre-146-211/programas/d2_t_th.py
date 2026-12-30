import numpy as np
from PIL import Image
src=open('d2_sq4.py').read().split("\nif __name__")[0]
exec(src)
u,br=arriba()
def p(x):
    im=Image.fromarray(fin(x),'RGBA');q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im);return q.convert('RGB').crop((140,300,200,360)).resize((360,360),Image.NEAREST)
G=Image.new('RGB',(725,360),'magenta');G.paste(p(u),(0,0));G.paste(p(br),(365,0));G.save('v/d2_t_th.png')
