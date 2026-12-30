# ampliar recortes de png/webp: salida escala ruta:cuadro:x0:y0:x1:y1 ...
import sys;from PIL import Image,ImageDraw
out=sys.argv[1];k=float(sys.argv[2]);S=[]
for n,a in enumerate(sys.argv[3:]):
    r,f,*b=a.split(':');b=list(map(int,b));im=Image.open(r);im.seek(int(f)) if int(f) else None
    x=im.convert('RGBA').crop(b);x=x.resize((int(x.width*k),int(x.height*k)),3)
    q=Image.new('RGBA',x.size,((214,210,200,255) if n%2==0 else (24,24,26,255)));q.alpha_composite(x);ImageDraw.Draw(q).text((3,3),f'{f} {b}',fill=(255,120,0));S.append(q.convert('RGB'))
W=sum(s.width for s in S);H=max(s.height for s in S)
cols=len(S) if W<=2400 else (len(S)+1)//2
cw=max(s.width for s in S);G=Image.new('RGB',(cw*cols,H*(-(-len(S)//cols))),(128,128,128))
for i,s in enumerate(S):G.paste(s,(i%cols*cw,i//cols*H))
G.save(out,quality=92)
