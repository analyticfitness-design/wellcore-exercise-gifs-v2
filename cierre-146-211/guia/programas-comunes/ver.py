"""ver.py salida ruta cols x0 y0 x1 y1 cuadros… : todos los cuadros sobre magenta (coordenadas 560)"""
import sys;from PIL import Image,ImageDraw
o,p,C=sys.argv[1],sys.argv[2],int(sys.argv[3]);x0,y0,x1,y1=map(int,sys.argv[4:8]);im=Image.open(p);n=im.n_frames
L=[]
for v in sys.argv[8:]:
    if '-' in v:
        a,b=v.split('-');b,*s=b.split(':');L+=range(int(a),int(b)+1,int(s[0]) if s else 1)
    else:L.append(int(v))
w=1980//C;h=int(w*(y1-y0)/(x1-x0));G=Image.new('RGB',(w*C,h*-(-len(L)//C)))
for j,f in enumerate(L):
    im.seek(f%n);x=im.convert('RGBA');k=x.width/560;bg=[(255,0,255,255),(24,24,26,255),(235,235,235,255)][0 if '--' not in sys.argv[0] else 0];q=Image.new('RGBA',x.size,bg);q.alpha_composite(x);q=q.crop([int(v*k) for v in(x0,y0,x1,y1)]).resize((w,h),1).convert('RGB');ImageDraw.Draw(q).text((4,4),str(f),fill=(255,255,0));G.paste(q,(j%C*w,j//C*h))
G.save(o,quality=88)
