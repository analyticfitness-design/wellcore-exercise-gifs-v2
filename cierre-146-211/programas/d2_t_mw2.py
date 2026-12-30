import numpy as np
from PIL import Image,ImageDraw
src=open('d2_sq3.py').read().split("\nif __name__")[0]
exec(src)
from reparar import leer
F,_=leer('g/monster-walk-con-banda-mujer.webp')
f=Image.fromarray(F[48]).convert('RGBA').resize((560,752),Image.LANCZOS)
q=Image.new('RGBA',f.size,(225,222,215,255));q.alpha_composite(f);q=q.convert('RGB')
d=ImageDraw.Draw(q)
d.line(ARR+[ARR[0]],fill=(0,0,255),width=1);d.line(AL+[AL[0]],fill=(0,255,0),width=1);d.line(AR+[AR[0]],fill=(0,255,255),width=1)
G=Image.new('RGB',(1000,500),'magenta')
G.paste(q.crop((160,310,260,410)).resize((500,500),Image.NEAREST),(0,0))
G.paste(q.crop((300,310,400,410)).resize((500,500),Image.NEAREST),(500,0))
G.save('v/d2_t_mw2.png')
