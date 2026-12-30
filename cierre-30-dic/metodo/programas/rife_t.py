import sys,time,numpy as np
from PIL import Image
from rife_ncnn_vulkan_python import Rife
import rife_ncnn_vulkan_python as r,os
m=sys.argv[1];t=time.time();R=Rife(gpuid=0,model=m,num_threads=4) if m!='x' else None
im=Image.open('/root/w/aud/g/press-arnold-con-mancuerna.webp')
def f(i):
    im.seek(i);a=im.convert('RGBA').resize((560,752) if im.width/im.height<.76 else (560,int(560*im.height/im.width)));b=Image.new('RGBA',a.size,(128,128,128,255));b.alpha_composite(a);return b.convert('RGB')
A,B=f(4),f(6);print(im.size,A.size,time.time()-t);t=time.time()
C=R.process(A,B,timestep=.5);print(time.time()-t)
S=Image.new('RGB',(A.width*4,A.height))
for k,x in enumerate((A,C,f(5),B)):S.paste(x,(A.width*k,0))
S.save('/root/w/t3/rt.jpg')
