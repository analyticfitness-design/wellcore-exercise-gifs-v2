import sys,numpy as np;from PIL import Image
for r in sys.argv[1:]:
    im=Image.open(r);B=[]
    for i in range(im.n_frames):
        im.seek(i);a=np.array(im.convert('RGBA'))[...,3];ys,xs=np.nonzero(a>40);B.append((xs.min(),ys.min(),xs.max(),ys.max()))
    B=np.array(B);print(r.split('/')[-1],im.size,im.n_frames,'x',B[:,0].min(),B[:,2].max(),'y',B[:,1].min(),B[:,3].max())
