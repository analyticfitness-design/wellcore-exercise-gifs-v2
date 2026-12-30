import numpy as np
from PIL import Image
import d2_fh2
from b5_com import des
k=d2_fh2.cfg()
S=[]
im=Image.fromarray(des(k['base']).round().clip(0,255).astype(np.uint8),'RGBA');q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im)
S.append(q.convert('RGB').crop((290,390,370,450)).resize((600,450),Image.BICUBIC))
for u in (0,int(.57*114)):
    d=d2_fh2.anima(u,k)
    im=Image.fromarray(d,'RGBA');q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im)
    S.append(q.convert('RGB').crop((300,330,500,480)).resize((600,450),Image.LANCZOS))
G=Image.new('RGB',(1810,450),'magenta')
for i,s in enumerate(S):G.paste(s,(605*i,0))
G.save('v/d2_t_h.png')
