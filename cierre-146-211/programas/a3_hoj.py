# a3_hoj.py salida n slug... : n momentos por fila con numero de cuadro
import sys;from PIL import Image,ImageDraw
o,n=sys.argv[1],int(sys.argv[2]);S=sys.argv[3:];w=1980//n;h=int(w*752/560);G=Image.new('RGB',(w*n,h*len(S)),(255,0,255))
for r,s in enumerate(S):
    im=Image.open(s if '/' in s else f'g/{s}.webp');N=im.n_frames
    for j in range(n):
        f=j*N//n;im.seek(f);x=im.convert('RGBA');q=Image.new('RGBA',x.size,(200,200,205,255));q.alpha_composite(x);q=q.convert('RGB').resize((w,int(w*x.height/x.width)));G.paste(q,(j*w,r*h));d=ImageDraw.Draw(G);d.text((j*w+3,r*h+3),f'{f}/{N}',fill=(255,0,0))
    d.text((3,r*h+16),s+str(im.size),fill=(0,0,255))
G.save(o,quality=85)
