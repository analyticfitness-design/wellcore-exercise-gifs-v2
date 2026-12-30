from comun import *
from PIL import ImageDraw,ImageFont
def reja(e,i,box,esc,out,paso=10):
    p=np.load(f'prep/{e}-{i}.npy'); x0,y0,x1,y1=box
    c=Image.fromarray(sobre(des(p))[y0:y1,x0:x1]); c=c.resize((c.width*esc,c.height*esc),Image.LANCZOS); d=ImageDraw.Draw(c)
    for x in range((x0//paso+1)*paso,x1,paso):
        X=(x-x0)*esc; d.line([(X,0),(X,6 if x%50 else 14)],fill=(0,90,255)); 
        if x%20==0: d.text((X-8,16),str(x),fill=(0,60,200))
    for y in range((y0//paso+1)*paso,y1,paso):
        Y=(y-y0)*esc; d.line([(0,Y),(6 if y%50 else 14,Y)],fill=(0,90,255))
        if y%20==0: d.text((16,Y-5),str(y),fill=(0,60,200))
    c.save(out)
import sys
if __name__=='__main__':
    e=sys.argv[1]; box=tuple(map(int,sys.argv[2:6])); esc=int(sys.argv[6])
    ims=[]
    for i in range(1,6):
        reja(e,i,box,esc,f'prep/r{i}.png'); ims.append(Image.open(f'prep/r{i}.png'))
    W,H=ims[0].size; S=Image.new('RGB',(W*3+8,H*2+4),(200,0,200))
    for k,im in enumerate(ims): S.paste(im,((k%3)*(W+4),(k//3)*(H+4)))
    S.save(f'prep/reja-{e}.png')
