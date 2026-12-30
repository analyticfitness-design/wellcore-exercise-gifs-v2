import glob,os,sys,numpy as np
from PIL import Image,ImageDraw
L=sorted(glob.glob('/root/w/aud/g/*-mujer.webp'));print(len(L));C=18
for p in range(0,len(L),108):
    S=Image.new('RGB',(C*110,6*165),(255,0,255));D=ImageDraw.Draw(S)
    for i,f in enumerate(L[p:p+108]):
        im=Image.open(f);im.seek(0);im=im.convert('RGBA').resize((110,148));x,y=i%C*110,i//C*165;S.paste(im,(x,y),im);n=os.path.basename(f)[:-11];D.text((x,y+146),n[:19],fill=(255,255,0));D.text((x,y+155),n[19:38],fill=(255,255,0))
    S.save(f'cat{p//108}.jpg',quality=85)
