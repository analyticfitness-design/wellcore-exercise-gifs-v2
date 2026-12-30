import sys;from PIL import Image
# c2_z57.py ruta salida caja escala indices...
p,sal=sys.argv[1:3];b=[int(v) for v in sys.argv[3].split(',')];k=float(sys.argv[4]);ids=[int(v) for v in sys.argv[5].split(',')]
im=Image.open(p);S=[]
from PIL import ImageDraw
for i in ids:
    im.seek(i);x=im.convert('RGBA').crop(b);x=x.resize((int(x.width*k),int(x.height*k)),3);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);ImageDraw.Draw(q).text((3,3),str(i),fill=(255,255,0));S.append(q.convert('RGB'))
C=6;w,h=S[0].size;G=Image.new('RGB',(C*(w+4),((len(S)+C-1)//C)*(h+4)),(0,255,0))
for n,x in enumerate(S):G.paste(x,(n%C*(w+4),n//C*(h+4)))
G.save(sal,quality=92)
