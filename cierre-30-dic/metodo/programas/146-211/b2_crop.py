"""python3 b2_crop.py prueba.jpg salida k x0 y0 x1 y1 i1,i2 (cuadros de una prueba de 5 o n columnas)"""
import sys
from PIL import Image
im=Image.open(sys.argv[1]);n=int(sys.argv[9]) if len(sys.argv)>9 else 5;W=im.width//n;x0,y0,x1,y1=map(int,sys.argv[4:8]);k=float(sys.argv[3])
ids=[int(i) for i in sys.argv[8].split(',')];S=Image.new('RGB',(int(len(ids)*(x1-x0)*k),int((y1-y0)*k)))
for j,i in enumerate(ids):S.paste(im.crop((W*i+x0,y0,W*i+x1,y1)).resize((int((x1-x0)*k),int((y1-y0)*k))),(int(j*(x1-x0)*k),0))
S.save(sys.argv[2])
