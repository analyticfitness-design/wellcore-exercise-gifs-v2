import sys,numpy as np
from PIL import Image
from a2_silvia import *
for i in [int(x) for x in sys.argv[1].split(',')]:
    Image.fromarray(des(np.round(cuerpo(i)))).save(f'v/b1_cu{i}.png')
