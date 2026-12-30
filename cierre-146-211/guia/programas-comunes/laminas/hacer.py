import os,base64,html,csv
from datos import D,no,R
from PIL import Image;import io
fix=lambda s:s.replace('en el marco de la puerta','en la puerta').replace('Aperturas de pecho con mancuerna en banco','Aperturas con mancuerna en banco').replace('Press de pecho con mancuerna agarre cerrado banco inclinado','Press inclinado con mancuerna, agarre cerrado').replace('Extensión de tríceps con mancuerna en banco declinado','Tríceps con mancuerna en banco declinado').replace('detras','detrás').replace('talon ','talón ').replace('Brazos en w','Brazos en W').replace('Curl inverso bíceps','Curl inverso de bíceps').replace('Curl muñeca','Curl de muñeca').replace('captain chair','en silla de capitán').replace('b stance','B-stance')
os.makedirs('h',exist_ok=True);[os.remove('h/'+f) for f in os.listdir('h')]
O=['Pierna','Glúteo e isquiotibiales','Espalda','Pecho','Hombro','Bíceps y antebrazo','Tríceps','Abdomen','TRX y vacuum','Movilidad'];D['TRX y vacuum']=D.pop('TRX')+D.pop('Vacuum')
b64=lambda p:base64.b64encode(open(p,'rb').read()).decode()
def th(p):
    im=Image.open(p).convert('RGBA');bb=im.getchannel('A').point(lambda v:255*(v>90)).getbbox();im=im.crop(bb);o=io.BytesIO();im.save(o,'PNG');return base64.b64encode(o.getvalue()).decode()
CSS="""@font-face{font-family:'Archivo Ancha';src:url('file://%s') format('woff2');font-weight:100 900;font-stretch:100%% 125%%}*{box-sizing:border-box;margin:0}
body{width:1080px;height:1920px;background:#0E0E10;color:#F4F2EE;font-family:'Archivo Ancha';font-stretch:125%%;padding:64px 48px 40px;position:relative}
header{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:34px;height:110px}h1{font-weight:850;font-size:62px;line-height:1;letter-spacing:-.02em;max-width:820px}header p{font-size:32px;font-weight:300;color:#B9B6B0}
.g{display:grid;grid-template-columns:1fr 1fr;gap:12px 20px}.c{display:flex;gap:16px;align-items:center;height:156px;overflow:hidden}.m{width:128px;height:148px;border-radius:14px;background:#D9D7D2;flex:none;display:flex;align-items:center;justify-content:center}.m img{max-width:118px;max-height:136px}.m.n{text-align:center;background:none;border:2px solid #3A3A3E;color:#8E8B86;font-size:32px;font-weight:600;font-stretch:100%%}
.t{flex:1;min-width:0;font-size:32px;line-height:1.06;font-weight:600;font-stretch:112%%;letter-spacing:-.02em}.t b{color:#FF5A5A;font-weight:850}.t i{display:block;font-style:normal;font-weight:300;color:#B9B6B0;margin-top:3px}
footer{position:absolute;left:48px;right:48px;bottom:36px;display:flex;justify-content:space-between;align-items:center;font-size:28px;font-weight:300;color:#B9B6B0}footer img{height:38px}"""%(R+'public/fonts/archivo-ancha-latin.woff2')
logo='<img src="data:image/webp;base64,%s">'%b64(R+'public/brand/wellcore-compacto-blanco-480.webp')
Q={'Los dos':'Hombre y mujer','Hombre':'Hombre','Mujer':'Mujer'};n=0;k=0;F=[]
def pag(t,sub,cards,pie):
    global k;k+=1;filas=-(-cards.count('class=c')//2);alto=min(232,(1615-12*filas)//filas);cards=f'<style>.c{{height:{alto}px}}.m{{height:{alto-8}px;width:{min(168,int(alto*.82))}px}}.m img{{max-width:{min(168,int(alto*.82))-10}px;max-height:{alto-20}px}}.t{{font-size:{34 if alto>195 else 32}px}}</style>'+cards;open(f'h/{k:02d}.html','w').write(f'<!doctype html><meta charset=utf-8><style>{CSS}</style><header><h1>{t}</h1><p>{sub}</p></header><div class=g>{cards}</div><footer><span>{pie}</span>{logo}</footer>')
for g in O:
    L=D[g];P=-(-len(L)//18);a=-(-len(L)//P)
    for j in range(P):
        C=''
        for pr,nm,q,im,tu in L[j*a:j*a+a]:
            n+=1;nm=fix(nm);F.append((n,g,nm,Q[q],'Tu lista' if tu else ''))
            C+=f'<div class=c><div class="m{"" if im else " n"}">'+(f'<img src="data:image/png;base64,{th(im)}">' if im else 'Nuevo' if q=='Los dos' else 'Sin foto')+f'</div><div class=t><b>{n}</b> {html.escape(nm)}<i>{Q[q]}</i></div></div>'
        pag(g,f'{j+1} de {P}' if P>1 else '',C,'Dime los números que no quieres')
C=''.join(f'<div class=c><div class=t>{html.escape(fix(a))}<i>{Q[q]}</i></div></div>' for a,q in no)
pag('Estos no los haría','',C,'Son caseros, repetidos o poco usados')
w=csv.writer(open('/mnt/project-files/ejercicios-animados/para-telegram/lista-numerada.csv','w',encoding='utf-8-sig',newline=''));w.writerow(['Número','Músculo','Ejercicio','Falta en','Origen']);w.writerows(F);print(n,k,sum(2 if f[3]=='Hombre y mujer' else 1 for f in F))
