import sys,numpy as np
from PIL import Image
sys.argv=['x','0']
src=open('c2_ph.py').read().split('if len(sys.argv)>1:')[0]
exec(src)
for n,a in (('up',UP),('fo',FO),('ma',HANDS),('tr',TORSO)):Image.fromarray(des(a)).save(f'v/c2_t_{n}.png')
