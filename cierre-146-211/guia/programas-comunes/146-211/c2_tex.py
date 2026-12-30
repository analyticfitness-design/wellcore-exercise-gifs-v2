import sys,numpy as np,cv2
from PIL import Image
sys.argv=['x']
import b2_175m as H
u,f,h=H.texturas()
for n,a in (('u',u),('f',f),('h',h)):
    Image.fromarray(H.des(a)).save(f'v/c2_tx_{n}.png')
print('ok')
