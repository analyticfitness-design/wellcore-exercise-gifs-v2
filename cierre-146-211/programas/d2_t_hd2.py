import numpy as np
from PIL import Image
import d2_hd
r=d2_hd.baja(np.load('/tmp/d2_h3/v2/o57.npy').astype(np.uint8),57)
def p(a):
    im=Image.fromarray(a,'RGBA');q=Image.new('RGBA',im.size,(225,222,215,255));q.alpha_composite(im);return q.convert('RGB').crop((180,430,420,590)).resize((960,640),Image.LANCZOS)
G=Image.new('RGB',(1925,640),'magenta')
G.paste(p(np.load('/tmp/d2_h3/v2/o57.npy').astype(np.uint8)),(0,0));G.paste(p(r),(965,0));G.save('v/d2_t_hd2.png')
