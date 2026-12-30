from PIL import Image
import numpy as np,cv2
from b2_167b import B,cuadro
im=Image.open('t3/crunch-abdominal-en-maquina-total.webp');im.seek(0);m=np.array(im.convert('RGBA').resize((560,752)))
M=cv2.estimateAffinePartial2D(np.float32([(311,620),(205,294),(330,573)]),np.float32([(283,700),(201,321),(312,640)]))[0];print(M.round(2))
w=cv2.warpAffine(m,M,(560,752),flags=cv2.INTER_CUBIC)
o=Image.new('RGBA',(1680,752),(150,200,150,255))
for k,a in enumerate((w,B,cuadro(0))):o.alpha_composite(Image.fromarray(a),(560*k,0))
o.convert('RGB').save('v/b2_g.jpg',quality=92)
