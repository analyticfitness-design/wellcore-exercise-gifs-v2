import sys
from PIL import Image, ImageDraw
D='/root/w/t3/codex_in/r1'; R='/mnt/project-files/ejercicios-animados/codex-posturas'
for e in ['101-mujer','140-mujer','143-mujer']:
    S=Image.new('RGB',(5*320,2*480),(128,128,128))
    for i in range(1,6):
        S.paste(Image.open(f'{R}/{e}/pose{i}-hombre.png').convert('RGB').resize((320,480)),((i-1)*320,0))
        S.paste(Image.open(f'{D}/{e}/pose{i}.png').convert('RGB').resize((320,480)),((i-1)*320,480))
    S.save(f'hoja-{e}.png')
