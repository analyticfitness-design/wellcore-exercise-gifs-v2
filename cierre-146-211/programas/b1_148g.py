# b1_148g.py salida fuente cuadros x0 y0 x1 y1 k cols : momentos ampliados con rejilla de 10
import sys;from PIL import Image,ImageDraw
out,r,fr,x0,y0,x1,y1,k,C=sys.argv[1],sys.argv[2],eval(sys.argv[3]),*map(int,sys.argv[4:8]),float(sys.argv[8]),int(sys.argv[9])
im=Image.open(r if '/' in r else f'g/{r}.webp');S=[]
for f in fr:
    im.seek(f);x=im.convert('RGBA');x=x.resize((560,int(x.height*560/x.width)),3).crop((x0,y0,x1,y1));x=x.resize((int(x.width*k),int(x.height*k)),Image.LANCZOS);q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
    for v in range(-(-x0//10)*10,x1,10):
        X=(v-x0)*k;d.line([(X,0),(X,q.height)],fill=(0,0,200,50) if v%50 else (255,0,0,110));d.text((X+1,1),str(v%1000),fill=(0,0,0))
    for v in range(-(-y0//10)*10,y1,10):
        Y=(v-y0)*k;d.line([(0,Y),(q.width,Y)],fill=(0,0,200,50) if v%50 else (255,0,0,110));d.text((1,Y+1),str(v),fill=(0,0,0))
    d.text((q.width-40,q.height-14),'f%d'%f,fill=(200,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(S[0].width*min(C,len(S)),S[0].height*-(-len(S)//C)))
for i,q in enumerate(S):G.paste(q,(i%C*q.width,i//C*q.height))
G.save(out,quality=90)
