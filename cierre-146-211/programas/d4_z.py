import sys,importlib
import numpy as np
from PIL import Image
# python3 d4_z.py modulo cuadro x0 y0 x1 y1 k [salida]
M=importlib.import_module(sys.argv[1]);i=int(sys.argv[2]);x0,y0,x1,y1=map(int,sys.argv[3:7]);k=float(sys.argv[7]);out=sys.argv[8] if len(sys.argv)>8 else 'v/d4_z.jpg'
a=M.cuadro(i)
c=Image.fromarray(a).crop((x0,y0,x1,y1)).resize((int((x1-x0)*k),int((y1-y0)*k)),Image.LANCZOS)
S=Image.new('RGBA',(c.width*2+10,c.height),(255,0,255,255))
for n,bg in enumerate([(236,232,224,255),(22,22,26,255)]):
    q=Image.new('RGBA',c.size,bg);q.alpha_composite(c);S.paste(q,(n*(c.width+10),0))
S.convert('RGB').save(out,quality=92)
