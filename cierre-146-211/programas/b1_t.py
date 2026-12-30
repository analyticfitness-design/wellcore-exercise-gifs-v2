# b1_t.py salida archivo cuadros x0 y0 x1 y1 k cols : momentos recortados con rejilla (coord 560)
import sys;from PIL import Image,ImageDraw
out,r,fr,x0,y0,x1,y1,k,C=sys.argv[1],sys.argv[2],sys.argv[3],*map(int,sys.argv[4:8]),float(sys.argv[8]),int(sys.argv[9])
im=Image.open(r if '/' in r else f'g/{r}.webp');F=eval(fr) if fr!='all' else range(im.n_frames);S=[]
for f in F:
    im.seek(f);x=im.convert('RGBA');e=x.width/560;x=x.resize((560,int(x.height/e)),3).crop((x0,y0,x1,y1));x=x.resize((int(x.width*k),int(x.height*k)),3);q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);d=ImageDraw.Draw(q)
    for v in range(-(-x0//20)*20,x1,20):d.line([((v-x0)*k,0),((v-x0)*k,6)],fill=(0,0,0));d.text(((v-x0)*k-8,7),str(v),fill=(0,0,0))
    for v in range(-(-y0//20)*20,y1,20):d.line([(0,(v-y0)*k),(6,(v-y0)*k)],fill=(0,0,0));d.text((8,(v-y0)*k-5),str(v),fill=(0,0,0))
    d.text((q.width-30,2),str(f),fill=(200,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(S[0].width*min(C,len(S)),S[0].height*-(-len(S)//C)))
for i,q in enumerate(S):G.paste(q,(i%C*q.width,i//C*q.height))
G.save(out,quality=90)
