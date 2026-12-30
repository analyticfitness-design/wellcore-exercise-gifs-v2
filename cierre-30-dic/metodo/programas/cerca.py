# cerca.py salida ruta x0 y0 x1 y1 cuadros... : recortes ampliados con rejilla (coordenadas de 560)
import sys;from PIL import Image,ImageDraw
o,p,x0,y0,x1,y1=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:7]);im=Image.open(p);S=[];L=[int(v) for v in sys.argv[7:]];Z=min(1900/((x1-x0)*min(len(L),4)),900/(y1-y0))
for f in L:
    im.seek(f);x=im.convert('RGBA');k=x.width/560;q=Image.new('RGBA',x.size,(190,205,215,255));q.alpha_composite(x);q=q.crop([int(v*k) for v in(x0,y0,x1,y1)]).resize((int((x1-x0)*Z),int((y1-y0)*Z)),1).convert('RGB');d=ImageDraw.Draw(q)
    for v in range(x0-x0%20+20,x1,20):d.line([((v-x0)*Z,0),((v-x0)*Z,q.height)],fill=(120,160,235));d.text(((v-x0)*Z+1,0),str(v),fill=(180,0,180))
    for v in range(y0-y0%20+20,y1,20):d.line([(0,(v-y0)*Z),(q.width,(v-y0)*Z)],fill=(120,160,235));d.text((0,(v-y0)*Z),str(v),fill=(180,0,180))
    d.text((40,14),f'f{f}',fill=(220,0,0));S.append(q)
w,h=S[0].size;C=min(len(S),4);G=Image.new('RGB',(w*C+4*C,(h+4)*(-(-len(S)//4))))
for i,q in enumerate(S):G.paste(q,(i%C*(w+4),i//C*(h+4)))
G.save(o,quality=90)
