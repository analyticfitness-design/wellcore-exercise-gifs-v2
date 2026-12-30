"""quita el fleco blanco del recorte (bordes claros junto a transparencia) de una animación del banco"""
import sys, io, subprocess, numpy as np
from PIL import Image, ImageSequence
from scipy import ndimage
B='/home/user/wellcore-exercise-gifs-v2'
src, dst = sys.argv[1], sys.argv[2]
im=Image.open(io.BytesIO(subprocess.check_output(['git','-C',B,'show',f'origin/main:{src}'])))
F,D=[],[]
for f in ImageSequence.Iterator(im):
    F.append(np.array(f.convert('RGBA')).astype(float)); D.append(f.info.get('duration',125))
out=[]; tot=0
for a in F:
    rgb=a[...,:3].copy(); al=a[...,3]
    lum=rgb@[0.299,0.587,0.114]
    sat=(rgb.max(-1)-rgb.min(-1))/np.maximum(rgb.max(-1),1)
    dist=ndimage.distance_transform_edt(al>20)
    inner=(al>245)&(dist>=4)
    dd,(iy,ix)=ndimage.distance_transform_edt(~inner,return_indices=True)
    cin=rgb[iy,ix]; lin=cin@[0.299,0.587,0.114]
    fl=(al>0)&(dist<=3.5)&(sat<.28)&(lum>120)&(lum-lin>55)&(dd<=7)
    rgb[fl]=cin[fl]; tot+=int(fl.sum())
    out.append(Image.fromarray(np.dstack([rgb,al]).clip(0,255).astype(np.uint8)))
out[0].save(dst,save_all=True,append_images=out[1:],duration=D,loop=0,quality=92,method=4)
print(len(out),'cuadros; píxeles de fleco por cuadro:',tot//len(out))
