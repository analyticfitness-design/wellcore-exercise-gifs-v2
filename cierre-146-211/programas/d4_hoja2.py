import sys
from d4_lib import *
from PIL import Image, ImageDraw
import numpy as np
slug=sys.argv[2]; fr=[int(x) for x in sys.argv[3:]]; cols=6
tiles=[]
for f in fr:
    a=cargar(slug,f)
    t=Image.new('RGBA',(560,752),(128,190,130,255))
    t.alpha_composite(Image.fromarray(a.astype(np.uint8),'RGBA').crop((0,0,560,752)))
    t=t.resize((280,376)); ImageDraw.Draw(t).text((4,4),f'{f}',fill=(0,0,0,255)); tiles.append(t)
rows=(len(tiles)+cols-1)//cols
S=Image.new('RGB',(280*cols,376*rows),(255,255,255))
for i,t in enumerate(tiles): S.paste(t.convert('RGB'),(280*(i%cols),376*(i//cols)))
S.save(sys.argv[1],quality=85)
