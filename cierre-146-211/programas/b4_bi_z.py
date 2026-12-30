import sys,numpy as np
from PIL import Image
q=sys.argv[1];J=eval(sys.argv[2]);box=eval(sys.argv[3]);s=int(sys.argv[4]);cols=int(sys.argv[5])
T=[]
for i in J:
    im=Image.fromarray(np.load(f'/tmp/b4_bi{q}/{i:03d}.npy'));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);T.append(bg.crop(box).resize(((box[2]-box[0])*s,(box[3]-box[1])*s),3).convert('RGB'))
w,h=T[0].size;g=Image.new('RGB',(w*cols,h*-(-len(T)//cols)))
for k,x in enumerate(T):g.paste(x,((k%cols)*w,(k//cols)*h))
g.save(f'v/b4_biz_{q}.png')
