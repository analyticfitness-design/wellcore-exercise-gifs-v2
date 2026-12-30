import csv,re,unicodedata,os,json
R='/home/user/wellcore-laravel/';r=list(csv.DictReader(open(R+'docs/ejercicios-animados/inventario/LISTA-UNICA.csv',encoding='utf-8-sig')))
AC=dict(zip('abduccion aduccion triceps biceps elevacion extension maquina oblicuo jalon gluteo menton frances dinamica dinamico flexion bulgara arana muneca hacka presion rotacion atras sofa dias codo'.split(),'abducción aducción tríceps bíceps elevación extensión máquina oblicuo jalón glúteo mentón francés dinámica dinámico flexión búlgara araña muñeca hack presión rotación atrás sofá días codo'.split()))
def lindo(s):
    p=[AC.get(w.lower(),w.lower() if w.lower() not in('trx','ez','jm','v','smith','press') else w) for w in s.split()]
    s=' '.join(p);s=s[0].upper()+s[1:]
    for a,b in(('en smith','en Smith'),(' trx',' TRX'),('barra ez','barra EZ'),(' ez',' EZ'),('press arnold','press Arnold'),('Press arnold','Press Arnold'),('Jm press banca barra','JM press con barra'),('Jm press en banca','JM press'),('pallof','Pallof'),('meadows','Meadows'),('barra t ','barra T '),('v squat','V squat'),('agarre v','agarre V'),('bret contreras','Bret Contreras'),('Dominada supina','Dominada supina'),('sentadilla con cinturon','sentadilla con cinturón'),('cinturon','cinturón'),('Superman','Superman'),('Crunch abdominal en máquina total','Crunch abdominal en máquina'),('Estiramiento dinámico isquiotibiales','Estiramiento dinámico de isquiotibiales'),('Remo polea para deltoides','Remo en polea para deltoides'),('Press banca','Press de banca'),('Curl bíceps','Curl de bíceps'),('banco inclinado supinado','banco inclinado, supino'),('Press pecho','Press de pecho'),('banca barra','banca con barra')):s=s.replace(a,b)
    return s
sl=lambda s:re.sub(r'[^a-z0-9]+','-',unicodedata.normalize('NFD',s.lower()).encode('ascii','ignore').decode()).strip('-')
NO='''curl con botellas de agua|curl con toalla y resistencia de la pierna|curl de isquios con toalla en el piso|curl de isquios de pie sin carga|extension de triceps en la pared|remo a una mano con mochila|peso muerto con mochila|sentadilla con mochila|bulgara con pie en la silla|hip thrust con espalda en el sofa|fondos de triceps en silla|presion del talon sentado|jalon atras del cuello en polea|curl biceps con barra recostado en banco inclinado|curl biceps con mancuerna banco inclinado supinado|extension de triceps unilateral en polea|turkish get-up|movilidad de cuello'''.split('|')
TU='''clamshell con mancuerna|sissy squat|curl femoral con pelota de estabilidad|extension de espalda horizontal|avanzada con barra trasera|v squat inversa|v squat|buenos dias en v squat|step up en v squat|air lunge (bret contreras)|hack squat a una pierna|reverse hyper en maquina|reverse hyper en smith|peso muerto con agarre v en belt squat|hip thrust de pie en maquina'''.split('|')
G=[('Pierna',r'sentadilla|squat|zancada|avanzada|step up|step down|bulgara|pantorrilla|lunge|talon a una|tibial|aduccion|cuadriceps'),('Glúteo e isquiotibiales',r'glute|hip thrust|cadera|femoral|peso muerto|rack pull|buenos dias|clamshell|reverse hyper|extension de espalda|patada diagonal|pull through|isquio|frog'),('Espalda',r'remo|jalon|dominada|pulldown|pull over|pullover|encogimiento|superman|brazos en w'),('Pecho',r'pecho|crossover|apertura|press de? ?banca|press banca|flexiones|fondos en paralelas|press pecho'),('Hombro',r'hombro|militar|arnold|elevacion frontal|elevacion lateral|elevacion posterior|menton|face pull|pull apart|landmine|deltoides|rotacion externa'),('Bíceps y antebrazo',r'curl'),('Tríceps',r'triceps|frances|jm press|fondos en banco|hammer press'),('Abdomen',r'abdominal|crunch|giro ruso|captain|pallof|bird dog|plancha|flexion lateral|hollow|jalon lateral'),]
def grupo(n,t):
    k=unicodedata.normalize('NFD',n.lower()).encode('ascii','ignore').decode()
    if 'trx' in k:return 'TRX'
    if 'vacuum' in k or 'hipopresivo' in k:return 'Vacuum'
    F={'jalon lateral en polea con cuerda':'Espalda','elevacion de piernas captain chair':'Abdomen','remo al menton con barra':'Hombro','remo al menton con mancuerna':'Hombro','remo al menton con banda':'Hombro','remo polea para deltoides':'Hombro','elevacion de cadera en banco inclinado':'Glúteo e isquiotibiales','fondos de triceps en maquina':'Tríceps','elevacion cadera acostado flexionado':'Abdomen','press landmine a un brazo':'Hombro','curl femoral con pelota de estabilidad':'Glúteo e isquiotibiales','peso muerto con agarre v en belt squat':'Glúteo e isquiotibiales','buenos dias en v squat':'Glúteo e isquiotibiales','plancha con toque de hombro':'Abdomen','sentadilla profunda sostenida':'Movilidad','flexiones de pecho cerradas':'Pecho','jm press banca barra ez':'Tríceps','press banca con barra cerrado':'Tríceps','apertura de pecho declinado con mancuerna':'Pecho','deslizamiento de manos en la pared':'Movilidad','brazos en w boca abajo':'Movilidad','estiramiento dinamico isquiotibiales':'Movilidad'}
    if k in F:return F[k]
    if t[0]=='6' and not re.search('bicicleta|hollow|rotacion externa|aperturas en polea|crunch|elevacion cadera',k):return 'Movilidad'
    if t[0]=='6' and 'bicicleta' in k:return 'Abdomen'
    for g,p in G:
        if re.search(p,k):return g
    return '??'+n
P=R+'public/images/ejercicios/poster/';D={};no=[]
for x in r:
    h,m=x['Hombre']=='Falta',x['Mujer']=='Falta'
    if not(h or m):continue
    n=x['Ejercicio'];k=unicodedata.normalize('NFD',n.lower()).encode('ascii','ignore').decode();q='Los dos' if h and m else 'Hombre' if h else 'Mujer'
    if k in NO:no.append((lindo(n),q));continue
    im=None;s=sl(n)
    if 'otra cosa' not in x['Qué le pasa']:
        for c in ([s] if m and not h else [s+'-mujer',s] if h and not m else []):
            if os.path.exists(P+c+'.webp'):im=P+c+'.webp';break
    pr={'2':0,'3':0,'4':2,'5':2,'6':3}.get(x['Tanda'][0],4)
    if k in TU:pr=1
    D.setdefault(grupo(n,x['Tanda']),[]).append((pr,lindo(n),q,im,k in TU))
for g in D:D[g].sort(key=lambda t:t[0])
if __name__=='__main__':
    t=0
    for g in D:
        print('##',g,len(D[g]));t+=len(D[g])
        for a in D[g]:print('  ',a[0],a[1],'|',a[2],'|','img' if a[3] else '-','| TU' if a[4] else '')
    print(t,len(no),no);print(len(TU),sum(a[4] for g in D for a in D[g]))
