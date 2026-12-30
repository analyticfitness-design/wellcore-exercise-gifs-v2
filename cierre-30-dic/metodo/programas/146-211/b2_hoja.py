import sys,numpy as np
from PIL import Image,ImageDraw
from reparar import leer
out=sys.argv[1];S=[]
for a in sys.argv[2:]:
    p,i=a.split(':');F,D=leer(p) if p.endswith('webp') else (np.array(Image.open(p).convert('RGBA'))[None],None)
    i=min(int(i),len(F)-1);im=Image.fromarray(F[i]).resize((560,752))
    q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(im);d=ImageDraw.Draw(q)
    for x in range(0,560,50):d.text((x,2),str(x),fill=(0,0,0))
    for y in range(50,752,50):d.text((2,y),str(y),fill=(0,0,0))
    d.text((200,735),p.split('/')[-1][:30]+f' c{i}',fill=(0,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(566*len(S),752))
for k,q in enumerate(S):G.paste(q,(566*k,0))
G.save(out,quality=92)
