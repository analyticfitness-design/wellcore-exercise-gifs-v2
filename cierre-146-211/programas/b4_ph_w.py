import sys
from b4_ph import *
from PIL import Image,ImageDraw
G,L=prep()
def sh(z,box,s):
    im=Image.fromarray(des(z));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);x=bg.crop(box).resize(((box[2]-box[0])*s,(box[3]-box[1])*s),3).convert('RGB');d=ImageDraw.Draw(x)
    for gx in range(box[0]-box[0]%20+20,box[2],20):d.line([((gx-box[0])*s,0),((gx-box[0])*s,10)],fill=(0,0,0));d.text(((gx-box[0])*s-9,12),str(gx),fill=(0,0,0))
    for gy in range(box[1]-box[1]%20+20,box[3],20):d.line([(0,(gy-box[1])*s),(10,(gy-box[1])*s)],fill=(0,0,0));d.text((12,(gy-box[1])*s-5),str(gy),fill=(0,0,0))
    return x
box=(180,90,480,330)
sh(fin(G[14],L),box,4).save('v/b4_ph3.png')
