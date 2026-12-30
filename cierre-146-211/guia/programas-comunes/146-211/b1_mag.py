# b1_mag.py salida archivo cuadros x0 y0 x1 y1 k cols : sobre magenta
import sys;from PIL import Image,ImageDraw
out,r,fr,x0,y0,x1,y1,k,C=sys.argv[1],sys.argv[2],sys.argv[3],*map(int,sys.argv[4:8]),float(sys.argv[8]),int(sys.argv[9])
im=Image.open(r);F=eval(fr);S=[]
for f in F:
    im.seek(f%im.n_frames);x=im.convert('RGBA').crop((x0,y0,x1,y1));x=x.resize((int(x.width*k),int(x.height*k)),Image.LANCZOS);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);ImageDraw.Draw(q).text((3,3),str(f),fill=(0,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(S[0].width*min(C,len(S)),S[0].height*-(-len(S)//C)))
for i,q in enumerate(S):G.paste(q,(i%C*q.width,i//C*q.height))
G.save(out,quality=92)
