import sys;from PIL import Image,ImageDraw
L=sys.argv[2:];S=Image.new('RGB',(330*6,(330)*((len(L)*2+5)//6)),(150,200,150));k=0
for n in L:
    im=Image.open(n if '/' in n else f'g/{n}.webp')
    for fr in (0,im.n_frames//2 if im.n_frames<40 else im.n_frames*4//10):
        im.seek(fr);x=im.convert('RGBA');bb=x.getchannel('A').getbbox();x=x.crop(bb);x.thumbnail((320,300));S.paste(x,(k%6*330,k//6*330+20),x);ImageDraw.Draw(S).text((k%6*330,k//6*330+4),f'{n[:44]} {fr}/{im.n_frames}',fill=0);k+=1
S.save(sys.argv[1])
