import sys,numpy as np,cv2
from PIL import Image
prog=sys.argv[1];V=sys.argv[2];ds=[float(x) for x in sys.argv[3:]]
sys.argv=[prog,V]
exec(open(prog).read().split('n=108')[0])
for i,d in enumerate(ds):Image.fromarray(fin(cuadro(d))).save(f'v/{prog[:-3]}_{V}_{i}.png')
