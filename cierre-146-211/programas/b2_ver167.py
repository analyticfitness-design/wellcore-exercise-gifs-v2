import sys,numpy as np
from PIL import Image
from reparar import leer
F,D=leer(sys.argv[1]);idx=[int(i) for i in sys.argv[3].split(',')]
o=Image.new('RGBA',(560*len(idx),752),(150,200,150,255))
for k,i in enumerate(idx):o.alpha_composite(Image.fromarray(F[i]),(560*k,0))
o.convert('RGB').save(sys.argv[2],quality=92)
