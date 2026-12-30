import sys;from PIL import Image
q=sys.argv[1];im=Image.open(f"v/b3_f_brazos-en-w-boca-abajo{'-mujer' if q=='m' else ''}.webp")
S=Image.new('RGB',(1680,752),(205,205,205))
for k in range(3):
    im.seek(min(k,im.n_frames-1));x=im.convert('RGBA');c=(24,24,26,255) if k==2 else (205,205,205,255);b=Image.new('RGBA',x.size,c);b.alpha_composite(x);S.paste(b.convert('RGB'),(k*560,0))
S.save(f'v/b3_w13_{q}.jpg',quality=93)
