import sys,numpy as np
from PIL import Image,ImageDraw
def grid(path_arr,box,out,k=4):
    x=Image.fromarray(path_arr).convert('RGBA');q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x)
    q=q.convert('RGB').crop(box).resize(((box[2]-box[0])*k,(box[3]-box[1])*k),Image.LANCZOS);d=ImageDraw.Draw(q)
    for gx in range((box[0]//10+1)*10,box[2],10):
        d.line([((gx-box[0])*k,0),((gx-box[0])*k,10)],fill=(0,0,255))
        if gx%20==0:d.text(((gx-box[0])*k-8,12),str(gx),fill=(0,0,255))
    for gy in range((box[1]//10+1)*10,box[3],10):
        d.line([(0,(gy-box[1])*k),(10,(gy-box[1])*k)],fill=(0,0,255))
        if gy%20==0:d.text((13,(gy-box[1])*k-5),str(gy),fill=(0,0,255))
    q.save(out)
grid(np.load(sys.argv[1]).astype(np.uint8),(140,420,420,560),sys.argv[2])
