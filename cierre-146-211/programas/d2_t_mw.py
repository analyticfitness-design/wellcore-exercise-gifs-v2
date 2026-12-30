import numpy as np,cv2
from PIL import Image
from reparar import leer
from b5_com import pre,des
F,_=leer('g/monster-walk-con-banda-mujer.webp')
f=Image.fromarray(F[48]).convert('RGBA').resize((560,752),Image.LANCZOS)
q=Image.new('RGBA',f.size,(225,222,215,255));q.alpha_composite(f);q=q.convert('RGB')
G=Image.new('RGB',(900,600),'magenta')
G.paste(q.crop((210,190,360,290)).resize((900,600),Image.LANCZOS),(0,0))
G.save('v/d2_t_mw.png')
q.save('v/d2_t_mwf.png')
