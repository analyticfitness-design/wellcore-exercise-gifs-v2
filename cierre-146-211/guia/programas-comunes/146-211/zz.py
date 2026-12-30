# zz.py salida ruta:cuadro:x0:y0:x1:y1 ... ampliacion lado a lado con rejilla de 10 (coord 560)
import sys;from PIL import Image,ImageDraw
S=[]
for a in sys.argv[2:]:
    r,f,*b=a.split(':');b=list(map(int,b));im=Image.open(r);im.seek(int(f));x=im.convert('RGBA');e=x.width/560;k=900/(b[3]-b[1]);x=x.crop([int(v*e) for v in b]).resize((int((b[2]-b[0])*k),900),3);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);d=ImageDraw.Draw(q)
    for v in range(b[0]//10*10,b[2],10):d.line([((v-b[0])*k,0),((v-b[0])*k,900)],fill=(0,0,255,60) if v%50 else (255,0,0));d.text(((v-b[0])*k,0),str(v),fill=(0,0,0))
    for v in range(b[1]//10*10,b[3],10):d.line([(0,(v-b[1])*k),(q.width,(v-b[1])*k)],fill=(0,0,255));d.text((0,(v-b[1])*k),str(v),fill=(0,0,0))
    q.alpha_composite(Image.blend(Image.new('RGBA',x.size,(0,0,0,0)),x,.75));S.append(q.convert('RGB'))
G=Image.new('RGB',(sum(q.width for q in S),900));X=0
for q in S:G.paste(q,(X,0));X+=q.width
G.save(sys.argv[1],quality=88)
