import numpy as np
from PIL import Image
from b5_com import *
src=open('d2_hm3.py').read().split("\nif __name__")[0];G={};exec(src,G)
g=Image.new('RGB',(1100,600),(255,0,255))
for k,i in enumerate((40,60)):
    o=G['comp'](i);o=G['aductor'](o,i,.42 if i==40 else .95,__import__('musculo').fibras((752,560),70,5,1.6,24))
    x=Image.fromarray(fin(o));q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x)
    box=(180,270,360,470) if i==40 else (150,420,420,620)
    g.paste(q.crop(box).resize((540,600),Image.LANCZOS).convert('RGB'),(560*k,0))
g.save('v/d2_t7.jpg',quality=93)
