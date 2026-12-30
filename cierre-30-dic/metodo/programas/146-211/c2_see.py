# c2_see.py salida escala ruta[@cuadro][:x0:y0:x1:y1] ... muestra sobre fondo verde
import sys;from PIL import Image
k=float(sys.argv[2]);S=[]
for a in sys.argv[3:]:
    p,*b=a.split(':')
    f=0
    if '@' in p:p,f=p.split('@');f=int(f)
    im=Image.open(p);im.seek(f);x=im.convert('RGBA')
    if b:x=x.crop([int(v) for v in b])
    x=x.resize((int(x.width*k),int(x.height*k)),Image.BICUBIC);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);S.append(q.convert('RGB'))
G=Image.new('RGB',(sum(s.width+4 for s in S),max(s.height for s in S)),(255,0,255));X=0
for s in S:G.paste(s,(X,0));X+=s.width+4
G.save(sys.argv[1],quality=92);print(G.size)
