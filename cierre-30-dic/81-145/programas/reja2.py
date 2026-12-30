from comun import *
from reja import reja
import sys
e=sys.argv[1]; box=tuple(map(int,sys.argv[2:6])); esc=int(sys.argv[6]); ids=[int(v) for v in sys.argv[7].split(',')]; out=sys.argv[8]
ims=[]
for i in ids:
    reja(e,i,box,esc,f'prep/r{i}.png'); ims.append(Image.open(f'prep/r{i}.png'))
w,h=ims[0].size; S=Image.new('RGB',(len(ims)*(w+4),h),(200,0,200))
for k,im in enumerate(ims): S.paste(im,(k*(w+4),0))
S.save(out)
