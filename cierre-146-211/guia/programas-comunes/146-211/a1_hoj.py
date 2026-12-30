"""hoja: nombres -> 8 cuadros cada uno sobre gris claro. python3 a1_hoj.py salida n nombre..."""
import sys
from PIL import Image,ImageDraw
n=int(sys.argv[2]);R=[]
for s in sys.argv[3:]:
    im=Image.open(s if '/' in s else f'g/{s}.webp');N=getattr(im,'n_frames',1);print(s,im.size,N);w=int(2000/n);h=int(w*im.height/im.width);G=Image.new('RGB',(w*n,h),(190,200,190))
    for k in range(n):
        i=k*N//n;im.seek(i);q=im.convert('RGBA').resize((w,h),3);G.paste(q,(k*w,0),q);ImageDraw.Draw(G).text((k*w+4,4),str(i),fill=(200,0,0))
    R.append(G)
O=Image.new('RGB',(2000,sum(g.height for g in R)));y=0
for g in R:O.paste(g,(0,y));y+=g.height
O.save(sys.argv[1],quality=88)
