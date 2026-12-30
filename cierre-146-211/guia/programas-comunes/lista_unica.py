"""Une el catálogo, las que faltan y las que están mal en una sola lista sin repetidos. Uso: python3 lista_unica.py <carpeta con los .webp>"""
import re,os,sys,unicodedata,csv,collections
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../docs/ejercicios-animados/inventario/')
n=lambda s:re.sub(r'[^a-z0-9]+','-',unicodedata.normalize('NFD',s.lower()).encode('ascii','ignore').decode()).strip('-')
STOP={'de','en','con','a','al','la','el','y','una','un','del','por','para','agarre'};
llave=lambda s:tuple(sorted(w.rstrip('s') for w in n(s).split('-') if w not in STOP))
cat=sorted({f[:-5] for f in os.listdir(sys.argv[1]) if f.endswith('.webp')})
F={}   # llave -> fila
AL={'Apertura declinada con mancuerna':'Apertura de pecho declinado con mancuerna','Encogimiento con barra por detrás':'Encogimiento de hombros con barra detras','Face pull en polea':'Facepull en polea','Remo con mancuernas en banco inclinado':'Remo con mancuernas sobre banco inclinado','Rodillas altas contra la pared':'Wall drill rodillas altas contra la pared','Elevación de piernas en silla romana':'Elevacion de piernas captain chair','Brazo y pierna contrarios en cuatro apoyos':'Bird dog','Press de banca inclinado con barra':'Press banca inclinado con barra','Press frances con barra acostado':'Press frances con barra','Fondos sentado en máquina':'Fondos de pecho en máquina','Goblet squat':'Sentadilla goblet','Elevacion de talones sentado en maquina':'Elevacion de talones sentado','Jalon en polea':'Jalon al pecho en polea','Aperturas en maquina':'Aperturas en pec deck'}
AL={llave(a):b for a,b in AL.items()}
def fila(nombre):
    nombre=AL.get(llave(nombre),nombre);k=llave(nombre)
    if k not in F:F[k]=dict(nombre=nombre,h='Falta',m='Falta',que=[],t=9,logo=[])
    return F[k]
for s in cat:
    mu=s.endswith('-mujer');r=fila((s[:-6] if mu else s).replace('-',' ').capitalize());r['m' if mu else 'h']='Está'
def nota(r,que,t,v=None,est=None):
    if v and est:r[v]=est
    if que not in r['que']:r['que'].append(que)
    r['t']=min(r['t'],t)
mal=open(B+'ANIMACIONES-QUE-ESTAN-MAL.md').read();hechas=mal.split('tanda 1:**')[1].split('\n')[0];H={}
for parte in re.findall(r'([^()]+)\((mujer|hombre)\)',hechas):
    for x in re.split(r',| y ',parte[0]):
        if n(x):H[llave(x)]=parte[1][0]
sec=None;T={'Rojo':('Marca mal el músculo',2),'Hace':('Hace otro movimiento',2),'Cambia':('Cambia de dibujo a mitad',5),'La máquina':('Se borra la máquina',5),'Se sale':('Se sale del cuadro',5),'La figura':('Se ve muy pequeña',5),'La ropa':('Lleva logo ajeno',5)}
for l in mal.split('\n'):
    if l.startswith('## '):sec=next((v for k,v in T.items() if l[3:].startswith(k)),None)
    elif l.startswith('- ') and sec:
        x=l[2:].strip()
        if sec[0]=='Lleva logo ajeno':mu=x.endswith('-mujer');r=fila(x[:-6] if mu else x);nota(r,sec[0],sec[1]);continue
        m=re.match(r'(.+) \((hombre|mujer)\)',x);r=fila(m[1]);v=m[2][0]
        if H.get(llave(m[1]))==v:r[v]='Arreglada';continue
        nota(r,sec[0],sec[1],v,'Mal')
L=open(B+'LISTA-DE-ANIMACIONES-QUE-FALTAN.md').read();s=0;pl=False
for l in L.split('\n'):
    m=re.match(r'## (\d)\.',l)
    if m:s=int(m[1]);pl=False;continue
    if l.startswith('## '):s=20 if 'no corresponden' in l else 99;continue
    if l.startswith('**En planes'):pl=True
    if l.startswith('**Los dem'):pl=False
    if s==20 and l.startswith('| ') and '---' not in l and 'Ejercicio |' not in l:
        a=[c.strip() for c in l.strip('| ').split('|')];nota(fila(a[0]),'Muestra otra cosa: '+a[2],2,a[1][0].lower(),'Mal');continue
    x=None
    if s in(1,4) and l.startswith('| ') and '---' not in l and not re.match(r'\| (Ejercicio|Zona)',l):a=[c.strip() for c in l.strip('| ').split('|')];x=a[0] if s==1 else a[1]
    m=re.match(r'\d+\. (.+)',l)
    if m:x=m[1]
    if not x or s==99:continue
    x=x.rstrip('.');r=fila(x)
    if s in(5,6) and r['hm'[s==5]]=='Falta':r['hm'[s==5]]='Está'
    if s==5:nota(r,'Falta el hombre',3 if pl else 4,'h','Falta')
    elif s==6:nota(r,'Falta la mujer',3 if pl else 4,'m','Falta')
    elif s==7:nota(r,'Figura gris o dibujada',6,'h','Mal');r['m']='Falta'
    elif s==8:nota(r,'No existe',4)
    elif s==1:nota(r,'De tu lista',4)
    else:nota(r,'No existe',6)
for x in('Patada en cuadrupedia con superband','Elevación de piernas colgado'):r=fila(x);r['h']=r['m']='Hecha, sin subir'
TN={2:'2. Básicos que están mal',3:'3. Falta uno de los dos y se usa en planes',4:'4. Tu lista y los demás de fuerza',5:'5. Máquina borrada, encuadre y logo',6:'6. Movilidad, vacuum, TRX y figuras grises',9:'Está bien'}
R=sorted(F.values(),key=lambda r:(r['t'],n(r['nombre'])));o=csv.writer(open(sys.argv[2],'w',encoding='utf-8-sig',newline=''));o.writerow(['Ejercicio','Hombre','Mujer','Qué le pasa','Tanda'])
for r in R:o.writerow([r['nombre'][0].upper()+r['nombre'][1:],r['h'],r['m'],' · '.join(r['que']) or ('Revisar si falta la otra versión' if 'Falta' in(r['h'],r['m']) else ''),TN[r['t']]])
c=collections.Counter(TN[r['t']] for r in R);print(len(R),c)
0 and print([ (r['nombre'],r['h'],r['m']) for r in R if r['t']==9 and 'Falta' in (r['h'],r['m'])])
0 and print([ (r['nombre'],r['que']) for r in R if n(r['nombre']) not in {re.sub('-mujer$','',x) for x in cat} and r['t']<9][:80])
print({t:(sum(r['h'] in('Mal','Falta') for r in R if r['t']==t),sum(r['m'] in('Mal','Falta') for r in R if r['t']==t)) for t in TN})
