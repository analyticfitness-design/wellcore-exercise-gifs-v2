import sys
from PIL import Image
from b2_167b import cuadro
idx=[0,3,9,13,16]
o=Image.new('RGBA',(600*5,720),(150,200,150,255))
for k,i in enumerate(idx):
    im=Image.new('RGBA',(150,180),(150,200,150,255));im.alpha_composite(Image.fromarray(cuadro(i)[80:260,150:300]));o.paste(im.resize((600,720),3),(600*k,0))
o.convert('RGB').resize((2000,480),3).save('v/b2_t167h.jpg',quality=92)
