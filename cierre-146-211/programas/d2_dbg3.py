import sys,numpy as np
from PIL import Image
q=sys.argv[1]
_a=sys.argv;sys.argv=['x',q,'none']
src=open("d2_lib%d.py"%(4 if q=="m" else 3)).read().split("\nif __name__")[0];exec(src)
cc,k,K=prep()
p=K['A'];d=des(p)
x=Image.fromarray(d);b=Image.new('RGBA',x.size,(40,90,200,255));b.alpha_composite(x)
L=[b.crop((355,170,435,300)).resize((480,780),Image.NEAREST).convert('RGB'),Image.fromarray(d[...,3]).crop((355,170,435,300)).resize((480,780),Image.NEAREST).convert('RGB')]
g=Image.new('RGB',(970,780),(255,0,255))
for i,q_ in enumerate(L):g.paste(q_,(490*i,0))
g.save('v/d2_dbg3.png')
