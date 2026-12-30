"""ampliaciones de cuadros ya renderizados por un modulo: python3 d4_zz.py modulo salida x0 y0 x1 y1 i... (fondo claro/oscuro alterno)"""
import sys,importlib
from PIL import Image,ImageDraw
M=importlib.import_module(sys.argv[1]);out=sys.argv[2];box=tuple(map(int,sys.argv[3:7]));I=list(map(int,sys.argv[7:]))
S=[]
for j,i in enumerate(I):
    a=Image.fromarray(M.cuadro(i)).crop(box);k=600/max(a.width,a.height);a=a.resize((int(a.width*k),int(a.height*k)),Image.LANCZOS)
    q=Image.new('RGBA',a.size,(205,205,205,255) if j%2==0 else (24,24,26,255));q.alpha_composite(a);d=ImageDraw.Draw(q);d.text((3,3),str(i),fill=(255,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(sum(q.width+4 for q in S),max(q.height for q in S)),(255,0,255));x=0
for q in S:G.paste(q,(x,0));x+=q.width+4
G.save(out,quality=93)
