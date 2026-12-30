import glob,numpy as np
from PIL import Image
for p in sorted(glob.glob('rH/*.webp')):
    im=Image.open(p);d=0;borde=0;amin=255
    for i in range(im.n_frames):
        im.seek(i);im.load();d+=im.info.get('duration',0)
        a=np.asarray(im.convert('RGBA'))[...,3]
        borde=max(borde,a[0].max(),a[-1].max(),a[:,0].max(),a[:,-1].max());amin=min(amin,a.min())
    print(f'{p[3:]} {im.size} n={im.n_frames} ms={d} alfa_en_borde={borde} transparente={amin==0}')
