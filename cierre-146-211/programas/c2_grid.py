# c2_grid.py salida ruta cuadro x0 y0 x1 y1 escala : sobre verde con rejilla cada 10 y numeros cada 20
import sys;from PIL import Image,ImageDraw
sal,r,f=sys.argv[1:4];x0,y0,x1,y1=map(int,sys.argv[4:8]);k=float(sys.argv[8])
S=[]
for fr in f.split(','):
    im=Image.open(r);im.seek(int(fr));x=im.convert('RGBA').crop((x0,y0,x1,y1));x=x.resize((int(x.width*k),int(x.height*k)),3)
    q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
    for v in range((x0//10+1)*10,x1,10):
        d.line([((v-x0)*k,0),((v-x0)*k,q.height)],fill=(0,0,255,45 if v%50 else 150))
        if v%20==0:d.text(((v-x0)*k-8,2),str(v),fill=(0,0,0,255))
    for v in range((y0//10+1)*10,y1,10):
        d.line([(0,(v-y0)*k),(q.width,(v-y0)*k)],fill=(0,0,255,45 if v%50 else 150))
        if v%20==0:d.text((2,(v-y0)*k-5),str(v),fill=(0,0,0,255))
    d.text((q.width//2,q.height-14),fr,fill=(255,0,0,255));S.append(q.convert('RGB'))
G=Image.new('RGB',(sum(s.width+4 for s in S),S[0].height),(255,0,255));X=0
for s in S:G.paste(s,(X,0));X+=s.width+4
G.save(sal,quality=92)
