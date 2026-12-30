import sys,numpy as np,cv2
from PIL import Image,ImageDraw
src=open('a3_180.py').read().split("if __name__=='__main__':")[0];exec(src)
def show(q,T,r,kc):
    c=dict(FIG[q]);c['kc']=kc;cu,leg=parte(c);print(q,{k:c[k] for k in ('cad','kc','an','toe','hem','mus','sup')})
    mu,pi,k=dos(leg,c,r,(1.0,0,0))
    G=Image.new('RGB',(3*900,700),(150,200,150))
    for j,p in enumerate((leg,mu,pi)):
        im=Image.fromarray(des(p.astype(np.float32)));t=Image.new('RGBA',im.size,(150,200,150,255));t.alpha_composite(im)
        cr=(int(c['kc'][0])-90,int(c['kc'][1])-70,int(c['kc'][0])+90,int(c['kc'][1])+70);z=t.crop(cr).resize((900,700),3);d=ImageDraw.Draw(z)
        for x in range(cr[0]//10*10+10,cr[2],10):d.line([((x-cr[0])*5,0),((x-cr[0])*5,700)],fill=(0,0,255));d.text(((x-cr[0])*5+1,1),str(x),fill=(0,0,0))
        for y in range(cr[1]//10*10+10,cr[3],10):d.line([(0,(y-cr[1])*5),(900,(y-cr[1])*5)],fill=(0,0,255));d.text((1,(y-cr[1])*5+1),str(y),fill=(0,0,0))
        G.paste(z.convert('RGB'),(900*j,0))
    G.save(f'v/b4_leg{q}.png')
show('h',(.82,10,140),31,(393,420));show('m',(.82,10,140),32,(375,434))
