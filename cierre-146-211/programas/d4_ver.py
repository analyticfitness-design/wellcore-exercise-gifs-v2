"""python3 d4_ver.py ruta i j [y0 y1] : dos momentos a tamaño real, claro y oscuro"""
import sys
from PIL import Image
im=Image.open(sys.argv[1]);I=[int(sys.argv[2]),int(sys.argv[3])];y0,y1=(int(sys.argv[4]),int(sys.argv[5])) if len(sys.argv)>4 else (0,752)
S=Image.new('RGB',(1120,y1-y0))
for j,(i,bg) in enumerate(zip(I,[(205,205,205),(24,24,26)])):
    im.seek(i%im.n_frames);a=im.convert('RGBA');q=Image.new('RGBA',a.size,bg+(255,));q.alpha_composite(a);S.paste(q.convert('RGB').crop((0,y0,560,y1)),(j*560,0))
S.save('v/d4_a.jpg',quality=94)
