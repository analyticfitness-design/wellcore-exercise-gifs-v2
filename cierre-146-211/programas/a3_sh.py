# a3_sh.py salida ruta cols x0 y0 x1 y1 cuadros(a-b:s o n)... sobre magenta
import sys;from PIL import Image,ImageDraw
o,p,C=sys.argv[1],sys.argv[2],int(sys.argv[3]);b=list(map(int,sys.argv[4:8]));p=p if '/' in p else f'g/{p}.webp';im=Image.open(p);L=[]
for v in sys.argv[8:]:
    if '-' in v:
        a,q=v.split('-');q,*s=q.split(':');L+=range(int(a),int(q)+1,int(s[0]) if s else 1)
    else:L.append(int(v))
w=1980//C;k=im.width/560;h=int(w*(b[3]-b[1])/(b[2]-b[0]));G=Image.new('RGB',(w*C,h*-(-len(L)//C)))
for j,f in enumerate(L):
    im.seek(f%im.n_frames);x=im.convert('RGBA');q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);q=q.crop([int(v*k) for v in b]).resize((w,h),1).convert('RGB');ImageDraw.Draw(q).text((4,4),str(f),fill=(255,255,0));G.paste(q,(j%C*w,j//C*h))
G.save(o,quality=86)
