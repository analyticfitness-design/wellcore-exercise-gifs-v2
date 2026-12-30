import sys
from d4_lib import *
from PIL import Image, ImageDraw
import numpy as np
slugs=sys.argv[2:]
cols=6
tiles=[]
for s in slugs:
    try: im=Image.open(f'g/{s}.webp')
    except Exception as e: print(s,e); continue
    n=getattr(im,'n_frames',1)
    for f in (0,n//2):
        a=cargar(s,f); h=int(a.shape[0])
        t=Image.new('RGBA',(560,752),(128,190,130,255))
        src=Image.fromarray(a.astype(np.uint8),'RGBA')
        t.alpha_composite(src.crop((0,0,560,min(752,src.height))))
        t=t.resize((280,376))
        ImageDraw.Draw(t).text((4,4),f'{s} {f}/{n}',fill=(0,0,0,255))
        tiles.append(t)
rows=(len(tiles)+cols-1)//cols
S=Image.new('RGB',(280*cols,376*rows),(255,255,255))
for i,t in enumerate(tiles): S.paste(t.convert('RGB'),(280*(i%cols),376*(i//cols)))
S.save(sys.argv[1],quality=85)
