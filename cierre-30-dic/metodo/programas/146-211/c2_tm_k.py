import sys,numpy as np
from PIL import Image
sys.argv=['x','m']
src=open('b2_182.py').read().split("if __name__=='__main__':")[0]
exec(src)
import b2_182m as km
from pose import des
B=cuerpos('m')
for n,(k,b) in enumerate(zip(km.K,B)):Image.fromarray(des(b)).save(f'v/c2_tm_B{n}.png')
Image.fromarray(des(km.asa())).save('v/c2_tm_spr.png')
np.save('v/c2_tm_B.npy',np.stack(B));print(len(B),list(km.K))
