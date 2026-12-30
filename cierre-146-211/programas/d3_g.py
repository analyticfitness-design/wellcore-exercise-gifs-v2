# d3: ampliacion con rejilla: salida ruta cuadro x0 y0 x1 y1 [escala]
import sys;from PIL import Image,ImageDraw
out,r,f,*b=sys.argv[1:];x0,y0,x1,y1=map(int,b[:4]);k=float(b[4]) if len(b)>4 else 900/(x1-x0)
im=Image.open(r if '/' in r else f'g/{r}.webp');im.seek(int(f));x=im.convert('RGBA');e=x.width/560
x=x.crop([int(v*e) for v in (x0,y0,x1,y1)]).resize((int((x1-x0)*k),int((y1-y0)*k)),3)
q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
for v in range(x0//10*10,x1,10):
    d.line([((v-x0)*k,0),((v-x0)*k,q.height)],fill=(0,0,255,110) if v%50==0 else (0,0,255,40))
    if v%50==0:d.text(((v-x0)*k+2,2),str(v),fill=(0,0,0))
for v in range(y0//10*10,y1,10):
    d.line([(0,(v-y0)*k),(q.width,(v-y0)*k)],fill=(0,0,255,110) if v%50==0 else (0,0,255,40))
    if v%50==0:d.text((2,(v-y0)*k+2),str(v),fill=(0,0,0))
q.convert('RGB').save(out,quality=92)
