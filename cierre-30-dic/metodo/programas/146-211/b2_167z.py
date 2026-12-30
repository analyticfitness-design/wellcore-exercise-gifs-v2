import sys
from PIL import Image
from b2_167b import cuadro
o=Image.new('RGBA',(400*len(sys.argv[1:]),400),(150,200,150,255))
for k,i in enumerate(map(int,sys.argv[1:])):
    q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(cuadro(i)))
    o.paste(q.crop((290,120,410,240)).resize((400,400),3),(400*k,0))
o.convert('RGB').save('v/b2_h2.jpg')
