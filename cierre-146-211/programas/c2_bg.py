# c2_bg.py salida escala x0,y0,x1,y1 ruta@c ... sobre magenta (lo que no sea magenta es opaco)
import sys;from PIL import Image
k=float(sys.argv[2]);b=[int(v) for v in sys.argv[3].split(',')];S=[]
for a in sys.argv[4:]:
    p,f=a.split('@');im=Image.open(p);im.seek(int(f));x=im.convert('RGBA').crop(b);x=x.resize((int(x.width*k),int(x.height*k)),3)
    q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);S.append(q.convert('RGB'))
G=Image.new('RGB',(sum(s.width+6 for s in S),S[0].height),(0,255,0));X=0
for s in S:G.paste(s,(X,0));X+=s.width+6
G.save(sys.argv[1],quality=93)
