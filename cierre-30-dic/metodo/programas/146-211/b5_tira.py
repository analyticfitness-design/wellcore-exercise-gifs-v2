# b5_tira.py salida cols paso archivo ini fin
import sys;from PIL import Image,ImageDraw
out,col,paso,r,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6])
im=Image.open(r);I=list(range(a,min(b,im.n_frames),paso));S=Image.new('RGB',(col*210,282*(-(-len(I)//col))),(205,205,205));d=ImageDraw.Draw(S)
for k,i in enumerate(I):
    im.seek(i);x=im.convert('RGBA').resize((210,282));S.paste(x,(k%col*210,k//col*282),x);d.text((k%col*210+3,k//col*282+3),str(i),fill=(200,0,0))
S.save(out,quality=88)
