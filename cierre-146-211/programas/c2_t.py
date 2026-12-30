import sys,numpy as np
from PIL import Image
sys.argv=['x']
import b2_175m as M
from b2_175h import des
Image.fromarray(des(M.placa())).save('v/c2_torso.png')
