import sys
from PIL import Image,ImageDraw,ImageSequence
# uso: c4_frames.py salida nombre...  -> 6 cuadros de cada archivo de g/
out=sys.argv[1];files=sys.argv[2:]
G=Image.new('RGB',(280*6,376*len(files)),(190,200,190));d=ImageDraw.Draw(G)
for r,f in enumerate(files):
    im=Image.open(f'g/{f}.webp');n=getattr(im,'n_frames',1)
    for j in range(6):
        im.seek(int(j*(n-1)/5));x=im.convert('RGBA').resize((280,376))
        G.paste(x,(280*j,376*r),x)
    d.text((5,376*r+5),f'{f} n={n} {im.size}',fill=(0,0,0))
G.save(out,quality=90)
