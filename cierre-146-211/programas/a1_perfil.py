import sys,numpy as np
from PIL import Image
for r in sys.argv[1:]:
    im=Image.open(r);F=[]
    for i in range(im.n_frames):im.seek(i);F.append(np.asarray(im.convert('RGBA').resize((280,376))).astype(np.float32))
    d=np.array([np.abs(F[i]-F[i-1]).mean() for i in range(len(F))]);print(r,'med',np.median(d));print(' '.join('%.1f'%(x/np.median(d)) for x in d))
