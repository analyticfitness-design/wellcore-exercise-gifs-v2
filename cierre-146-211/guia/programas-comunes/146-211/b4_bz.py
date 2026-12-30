import sys
from b4_fr import fr
from PIL import Image,ImageDraw
def sh(f,box,s,lab):
    bg=Image.new('RGBA',f.size,(120,190,120,255));bg.alpha_composite(f);x=bg.crop(box).resize(((box[2]-box[0])*s,(box[3]-box[1])*s),3).convert('RGB');d=ImageDraw.Draw(x)
    for gx in range(box[0]-box[0]%20+20,box[2],20):d.line([((gx-box[0])*s,0),((gx-box[0])*s,10)],fill=(0,0,0));d.text(((gx-box[0])*s-9,12),str(gx),fill=(0,0,0))
    for gy in range(box[1]-box[1]%20+20,box[3],20):d.line([(0,(gy-box[1])*s),(10,(gy-box[1])*s)],fill=(0,0,0));d.text((12,(gy-box[1])*s-5),str(gy),fill=(0,0,0))
    d.text((60,30),lab,fill=(0,0,0));return x
if __name__=='__main__':
    out,path=sys.argv[1],sys.argv[2];box=tuple(map(int,sys.argv[3].split(',')));s=int(sys.argv[4]);cols=int(sys.argv[5]);J=list(map(int,sys.argv[6:]))
    F=fr(path);T=[sh(F[min(i,len(F)-1)],box,s,f'c{i}') for i in J];w,h=T[0].size
    g=Image.new('RGB',(w*cols,h*-(-len(T)//cols)),(0,0,0))
    for k,x in enumerate(T):g.paste(x,((k%cols)*w,(k//cols)*h))
    g.save(out)
