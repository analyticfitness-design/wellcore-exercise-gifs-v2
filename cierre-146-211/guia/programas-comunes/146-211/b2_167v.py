import sys,numpy as np
from PIL import Image
exec(open('b2_167r.py').read().split("if len(sys.argv)")[0].replace("sys.argv","[]"))
C=[int(c) for c in sys.argv[1].split(',')]
o=Image.new('RGBA',(1080*len(C),1080),(150,200,150,255))
for k,c in enumerate(C):
    u=c/100
    f=Image.new('RGBA',(360,360),(150,200,150,255));f.alpha_composite(Image.fromarray(pose(u)).crop((100,40,460,400)))
    o.alpha_composite(f.resize((1080,1080),3),(1080*k,0))
o.resize((640*len(C),640)).convert('RGB').save('v/b2_v.jpg',quality=93)
