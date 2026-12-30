# c2_pz.py programa u1,u2 x0,y0,x1,y1 escala salida [vars=valor...] : amplia cuadros de prueba de c2_pm / c2_ph
import sys,numpy as np
from PIL import Image
prog,us,caja,k,sal=sys.argv[1:6];extra=sys.argv[6:]
src=open(prog).read().split('if len(sys.argv)>1:')[0]
for e in extra:
    a,b=e.split('=>');src=src.replace(a,b)
sys.argv=['x'];exec(src)
caja=[int(v) for v in caja.split(',')];k=float(k);r=[]
for q in us.split(','):
    x=Image.fromarray(cuadro(float(q),1.0)).crop(caja);x=x.resize((int(x.width*k),int(x.height*k)),3)
    b=Image.new('RGBA',x.size,(150,200,150,255));b.alpha_composite(x);r.append(b.convert('RGB'))
n=min(3,len(r));w,h=r[0].size;G=Image.new('RGB',((w+4)*n,(h+4)*((len(r)+n-1)//n)),(255,0,255))
for i,x in enumerate(r):G.paste(x,(i%n*(w+4),i//n*(h+4)))
G.save(sal,quality=92)
