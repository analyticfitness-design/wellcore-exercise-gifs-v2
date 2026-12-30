import sys,glob,os
from PIL import Image,ImageDraw
t,m=sys.argv[1],8;A=sorted(glob.glob(t+'/*.webp'))
for j in range(0,len(A),m):
    L=A[j:j+m];S=Image.new('RGB',(1520,255*((len(L)+1)//2)),(235,232,225));d=ImageDraw.Draw(S)
    for i,p in enumerate(L):
        w=Image.open(p);n=w.n_frames
        for k in range(4):
            w.seek(int(n*[0,.2,.38,.52][k]));a=w.convert('RGBA').resize((188,252));S.paste(a,((i%2)*760+k*190,i//2*255),a)
        d.text(((i%2)*760+4,i//2*255+2),os.path.basename(p),fill=(200,0,0))
    S.save(f'v/mia_{t}_{j//m}.png')
