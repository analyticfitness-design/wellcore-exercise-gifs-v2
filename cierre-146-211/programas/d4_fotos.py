"""python3 d4_fotos.py modulo i j ... -> v/d4_f.jpg"""
import sys,importlib
from PIL import Image
M=importlib.import_module(sys.argv[1]);I=list(map(int,sys.argv[2:]))
G=Image.new('RGB',(560*len(I),752))
for j,i in enumerate(I):
    a=Image.fromarray(M.cuadro(i));q=Image.new('RGBA',a.size,(150,200,150,255) if j%2==0 else (30,30,34,255));q.alpha_composite(a);G.paste(q.convert('RGB'),(j*560,0))
G.crop((0,150,G.width,640)).save('v/d4_f.jpg',quality=92)
