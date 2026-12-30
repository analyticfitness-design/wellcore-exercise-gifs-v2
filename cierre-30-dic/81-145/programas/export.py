from PIL import Image
import json, os
OUT='/mnt/project-files/ejercicios-animados/codex-posturas'
W,H=1024,1536; G=(0,255,0,255)
def canvas(name,i):
    im=Image.open(name+'.webp'); im.seek(i); im.load(); a=im.convert('RGBA')
    s=W/a.width; hh=round(a.height*s); y=(H-hh)//2
    b=Image.new('RGBA',(W,H),G); b.alpha_composite(a.resize((W,hh),Image.LANCZOS),(0,y))
    return b.convert('RGB'), {'origen':name,'cuadro':i,'tamano_origen':a.size,'escala':s,'x':0,'y':y}
info={}
for ej,src,ids in [('101-mujer','press-de-banca-plano-en-smith',[0,5,9,12,16]),
                   ('140-mujer','curl-predicador-con-barra',[0,11,14,17,24]),
                   ('143-mujer','curl-bayesian-en-polea',[0,8,11,14,19])]:
    d=f'{OUT}/{ej}'; os.makedirs(d+'/salida',exist_ok=True)
    for k,i in enumerate(ids,1):
        im,t=canvas(src,i); im.save(f'{d}/pose{k}-hombre.png'); info[f'{ej}/pose{k}']=t
os.makedirs(OUT+'/silvia',exist_ok=True)
for n,f in [('silvia-de-pie','curl-de-bicep-a-un-brazo-en-polea-mujer'),('silvia-acostada','press-de-banca-con-mancuernas-mujer')]:
    im,_=canvas(f,0); im.save(f'{OUT}/silvia/{n}.png')
Image.open('/mnt/project-files/ejercicios-animados/figuras/mujer-a.png').convert('RGB').save(OUT+'/silvia/silvia-perfil.png')
json.dump(info,open(OUT+'/lienzo.json','w'),indent=1)
