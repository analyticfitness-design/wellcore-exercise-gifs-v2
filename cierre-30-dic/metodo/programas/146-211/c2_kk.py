import sys,numpy as np
from PIL import Image
sys.argv=['x']
src=open('b2_167r.py').read().split('if len(sys.argv)>1:')[0]
exec(src)
for j in (2,3,4):
    Image.fromarray(pose(KU[j])).save(f'v/c2_cm_k{j}.png')
