# b4_zf.py salida ruta x0 y0 x1 y1 esc cuadros...  : hoja de varios cuadros con rejilla (coord 560)
import sys;from PIL import Image,ImageDraw
o,r=sys.argv[1:3];x0,y0,x1,y1=map(int,sys.argv[3:7]);k=float(sys.argv[7]);F=[int(a) for a in sys.argv[8:]]
im=Image.open(r);S=[]
for f in F:
    im.seek(f);x=im.convert('RGBA').crop((x0,y0,x1,y1));x=x.resize((int(x.width*k),int(x.height*k)),3);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);d=ImageDraw.Draw(q,'RGBA')
    for v in range(x0//10*10+10,x1,10):d.line([((v-x0)*k,0),((v-x0)*k,q.height)],fill=(0,0,255,90) if v%50 else (255,0,0,160));d.text(((v-x0)*k+1,1),str(v),fill=(0,0,0))
    for v in range(y0//10*10+10,y1,10):d.line([(0,(v-y0)*k),(q.width,(v-y0)*k)],fill=(0,0,255,90) if v%50 else (255,0,0,160));d.text((1,(v-y0)*k+1),str(v),fill=(0,0,0))
    d.text((q.width//2,q.height-12),'c%d'%f,fill=(0,0,0));S.append(q.convert('RGB'))
n=len(S);c=min(n,int(sys.argv[0] and __import__('os').environ.get('C','4')));w,h=S[0].size
G=Image.new('RGB',(w*c,h*((n+c-1)//c)),'white')
for i,s in enumerate(S):G.paste(s,(i%c*w,i//c*h))
G.save(o)
