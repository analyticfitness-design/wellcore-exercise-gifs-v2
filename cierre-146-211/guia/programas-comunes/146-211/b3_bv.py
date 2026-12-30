import numpy as np;from PIL import Image
L=np.load('v/b3_bird_k.npy').astype(float)
G=Image.new('RGB',(2000,500))
for i,k in enumerate((2,3,4,5)):
    p=L[k];a=p[...,3:]/255;im=Image.fromarray((p[...,:3]+np.array([120,190,120])*(1-a)).clip(0,255).astype(np.uint8)).crop((300,300,500,500)).resize((500,500),3);G.paste(im,(i*500,0))
G.save('v/b3_c9.jpg',quality=92)
