# marcas de punos y codos sobre los momentos clave (revision)
import sys;from PIL import Image,ImageDraw
def marca(src,K,out,caja=(110,90,420,420),k=2.5):
    im=Image.open(f'g/{src}.webp');S=[]
    for f,(bl,el,br,er) in K.items():
        im.seek(f);x=im.convert('RGBA');x=x.resize((560,int(x.height*560/x.width)),3).crop(caja);x=x.resize((int(x.width*k),int(x.height*k)),3);q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);d=ImageDraw.Draw(q)
        T=lambda p:((p[0]-caja[0])*k,(p[1]-caja[1])*k)
        for b,e,c in ((bl,el,(255,255,0)),(br,er,(0,255,255))):
            X,Y=T(b);d.ellipse([X-6,Y-6,X+6,Y+6],outline=c,width=2);d.line([T(e),T(b)],fill=c,width=1)
        d.line([T(bl),T(br)],fill=(255,0,255),width=1);d.text((3,3),str(f),fill=(0,0,0));S.append(q.convert('RGB'))
    C=4;G=Image.new('RGB',(S[0].width*C,S[0].height*-(-len(S)//C)))
    for i,q in enumerate(S):G.paste(q,(i%C*q.width,i//C*q.height))
    G.save(out,quality=90)
