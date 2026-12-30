# b1_g.py salida archivo cuadro x0 y0 x1 y1 k : un momento ampliado, rejilla cada 10 (coord 560)
import sys;from PIL import Image,ImageDraw
out,r,f,x0,y0,x1,y1,k=sys.argv[1],sys.argv[2],int(sys.argv[3]),*map(int,sys.argv[4:8]),float(sys.argv[8])
im=Image.open(r if '/' in r else f'g/{r}.webp');im.seek(f);x=im.convert('RGBA');e=x.width/560;x=x.resize((560,int(x.height/e)),3).crop((x0,y0,x1,y1));x=x.resize((int(x.width*k),int(x.height*k)),Image.LANCZOS);q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
for v in range(-(-x0//10)*10,x1,10):
    X=(v-x0)*k;d.line([(X,0),(X,q.height)],fill=(0,0,200,70) if v%50 else (255,0,0,120));d.text((X+2,2),str(v),fill=(0,0,0))
for v in range(-(-y0//10)*10,y1,10):
    Y=(v-y0)*k;d.line([(0,Y),(q.width,Y)],fill=(0,0,200,70) if v%50 else (255,0,0,120));d.text((2,Y+1),str(v),fill=(0,0,0))
q.convert('RGB').save(out,quality=92)
