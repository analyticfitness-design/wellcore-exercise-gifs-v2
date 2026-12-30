#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Revisa los archivos de una tanda de los 211 ejercicios ANTES de aprobarlos. No reemplaza mirarlos: detecta lo
que a simple vista se pasa (archivo roto, sin transparencia, hombre y mujer iguales, copia de otro ejercicio).

USO
    python3 scripts/ejercicios/revisar-tanda.py ../wellcore-exercise-gifs-v2 v-squat v-squat-mujer
    python3 scripts/ejercicios/revisar-tanda.py ../wellcore-exercise-gifs-v2 --lista tanda.txt --rama origin/tanda-4

Con --rama lee los archivos de esa rama, sin cambiar la carpeta. Sale con error si algo falla.
«FALLA» no se sube. «MIRAR» pide abrir el archivo y decidir.
"""
import argparse
import io
import json
import os
import subprocess
import sys

from PIL import Image

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PORTADAS = os.path.join(RAIZ, 'public', 'images', 'ejercicios', 'poster')
FICHAS = os.path.join(RAIZ, 'database', 'data', 'ejercicios-211.json')


def sin_ext(nombre: str) -> str:
    base, ext = os.path.splitext(nombre)
    return base if ext in ('.gif', '.webp') else nombre



class Banco:
    """Los archivos del banco: de una rama de git o de la carpeta."""

    def __init__(self, carpeta: str, rama: str):
        self.carpeta, self.rama = carpeta, rama
        salida = subprocess.run(['git', '-C', carpeta, 'ls-tree', '-r', '-z', rama], capture_output=True, text=True, check=True).stdout
        self.sha = {}
        for linea in salida.split('\0'):
            if not linea:
                continue
            meta, nombre = linea.split('\t', 1)
            self.sha[nombre] = meta.split()[2]

    def leer(self, nombre: str) -> bytes:
        return subprocess.run(['git', '-C', self.carpeta, 'cat-file', 'blob', self.sha[nombre]], capture_output=True, check=True).stdout


def duracion(im: Image.Image) -> list:
    tiempos = []
    for i in range(getattr(im, 'n_frames', 1)):
        im.seek(i)
        im.load()
        tiempos.append(im.info.get('duration') or 0)
    return tiempos


def distancia(a: Image.Image, b: Image.Image) -> float:
    """Diferencia media entre dos cuadros sobre gris, de 0 a 255."""
    def plano(x):
        x = x.convert('RGBA').resize((70, 94))
        fondo = Image.new('RGBA', x.size, (128, 128, 128, 255))
        return Image.alpha_composite(fondo, x).convert('L').tobytes()
    pa, pb = plano(a), plano(b)
    return sum(abs(x - y) for x, y in zip(pa, pb)) / len(pa)


def con_rojo(q: Image.Image) -> float:
    """Qué parte de la figura está encendida en rojo. En 0, el músculo no está marcado."""
    b = q.tobytes()
    px = [b[i:i + 4] for i in range(0, len(b), 4)]
    figura = sum(1 for p in px if p[3] > 128)
    rojos = sum(1 for r, g, z, a in px if a > 128 and r > 150 and r - g > 105 and r - z > 105)
    return rojos / (figura or 1)


def revisar(nombre: str, datos: bytes) -> tuple:
    fallas, mirar = [], []
    try:
        im = Image.open(io.BytesIO(datos))
        tiempos = duracion(im)
    except Exception as e:  # noqa: BLE001 - cualquier error de lectura es un archivo roto
        return [f'no abre: {e}'], []
    n = len(tiempos)
    if n < 12:
        fallas.append(f'solo {n} cuadros')
    if im.info.get('loop', 1) != 0:
        fallas.append('no se repite sin fin')
    segundos = sum(tiempos) / 1000
    if not 1.5 <= segundos <= 12:
        mirar.append(f'dura {segundos:.1f} s')
    if abs(im.width / im.height - 0.7447) > 0.03:
        mirar.append(f'proporción distinta: {im.width}×{im.height}')

    cuadros, areas = [], []
    vacios = opacos = tocan = 0
    for i in range(n):
        im.seek(i)
        q = im.convert('RGBA').resize((140, 188))
        a = q.getchannel('A')
        px = a.tobytes()
        lleno = sum(1 for p in px if p > 200) / len(px)
        vacios += lleno < 0.02
        opacos += lleno > 0.97
        w, h = a.size
        tocan += any(px[y * w + x] > 200 for y in range(h) for x in (0, w - 1))
        cuadros.append(q)
        areas.append(lleno)
    if vacios:
        fallas.append(f'{vacios} cuadros vacíos')
    if opacos:
        fallas.append(f'{opacos} cuadros sin fondo transparente')
    if max(con_rojo(q) for q in cuadros) < 0.001:
        mirar.append('no se ve ningún músculo en rojo')
    if tocan:
        mirar.append(f'toca el borde de los lados en {tocan} cuadros')
    perdida = max((abs(areas[i] - areas[(i + 1) % n]) for i in range(n)), default=0) / (max(areas) or 1)
    if perdida > 0.12:
        mirar.append(f'el {perdida:.0%} de la imagen aparece o desaparece de golpe: confirma que la máquina o el banco no se borren')
    saltos = [distancia(cuadros[i], cuadros[(i + 1) % n]) for i in range(n)]
    # Un movimiento lento cambia poco de un cuadro al siguiente: también cuenta cuánto se aleja del primero.
    if n > 2 and max(saltos[:-1]) < 0.15 and max(distancia(cuadros[0], q) for q in cuadros) < 0.3:
        fallas.append('no se mueve')
    normal = sorted(saltos[:-1])[int((n - 1) * 0.9)] if n > 2 else 0
    if n > 2 and saltos[-1] > max(2 * normal, 1.5):
        mirar.append(f'salto al repetir ({saltos[-1]:.1f} contra {normal:.1f})')
    return fallas, mirar


def parecidas(base: str, inicio: Image.Image) -> list:
    """Ejercicios cuya portada es casi la misma imagen: puede ser la misma animación guardada con otro nombre."""
    salida = []
    for archivo in sorted(os.listdir(PORTADAS)):
        otro, ext = os.path.splitext(archivo)
        if ext == '.webp' and otro != base:
            with Image.open(os.path.join(PORTADAS, archivo)) as p:
                if distancia(inicio, p) < 1:
                    salida.append(otro)
    return salida


def main() -> int:
    ap = argparse.ArgumentParser(description='Revisa los archivos de una tanda antes de aprobarlos.')
    ap.add_argument('carpeta', help='copia de git del banco de animaciones')
    ap.add_argument('archivos', nargs='*')
    ap.add_argument('--lista', help='archivo de texto con un nombre por línea')
    ap.add_argument('--rama', default='HEAD')
    args = ap.parse_args()

    nombres = list(args.archivos)
    if args.lista:
        with open(args.lista, encoding='utf-8') as fh:
            nombres += [x.strip() for x in fh if x.strip()]
    bases = sorted({sin_ext(n) for n in nombres})
    if not bases:
        ap.error('no diste ningún nombre')

    with open(FICHAS, encoding='utf-8') as fh:
        fichas = json.load(fh)['ejercicios']
    dueno = {}
    for e in fichas:
        for sexo, archivo in e['archivos'].items():
            base, ext = os.path.splitext(archivo)
            dueno[base] = (e, sexo, ['.webp'] if ext == '.webp' else ['.gif', '.webp'])

    banco = Banco(args.carpeta, args.rama)
    por_sha = {}
    for n, s in banco.sha.items():
        por_sha.setdefault(s, []).append(n)

    malas = 0
    for base in bases:
        fallas, mirar = [], []
        if base not in dueno:
            fallas.append('nombre que ninguno de los 211 espera')
        else:
            e, sexo, exts = dueno[base]
            if sexo not in e['falta_en']:
                mirar.append('esa versión no estaba en la lista de las que faltaban')
            otro = 'mujer' if sexo == 'hombre' else 'hombre'
            pareja = e['archivos'][otro]
            if pareja not in banco.sha:
                mirar.append(f'todavía falta su pareja: {pareja}')
            for ext in exts:
                n = base + ext
                if n not in banco.sha:
                    fallas.append(f'falta {n}')
                    continue
                iguales = [x for x in por_sha[banco.sha[n]] if x != n]
                if iguales:
                    # Si la otra es una que falta por hacer, la mala es esa: se va cuando llegue la nueva.
                    pendientes = all(sin_ext(x) in dueno and dueno[sin_ext(x)][1] in dueno[sin_ext(x)][0]['falta_en'] for x in iguales)
                    nota = f'{n} es copia exacta de {", ".join(iguales)}'
                    (mirar if pendientes and sexo not in e['falta_en'] else fallas).append(nota)
                f, m = revisar(n, banco.leer(n))
                fallas += [f'{ext}: {x}' for x in f]
                mirar += [f'{ext}: {x}' for x in m]
            if len(exts) == 2 and all(base + x in banco.sha for x in exts):
                try:
                    a, b = (Image.open(io.BytesIO(banco.leer(base + x))) for x in exts)
                    if distancia(a, b) > 12:
                        fallas.append('el .gif y el .webp no muestran lo mismo')
                except Exception:  # noqa: BLE001 - ya quedó anotado que no abre
                    pass
            if base + exts[-1] in banco.sha:
                try:
                    iguales = parecidas(base, Image.open(io.BytesIO(banco.leer(base + exts[-1]))))
                    if iguales:
                        mirar.append(f'empieza igual que {", ".join(iguales)}: confirma que no sea el mismo movimiento')
                except Exception:  # noqa: BLE001 - ya quedó anotado que no abre
                    pass
        malas += bool(fallas)
        estado = 'FALLA' if fallas else 'MIRAR' if mirar else 'BIEN'
        print(f'{estado:5} {base}' + ''.join(f'\n      - {x}' for x in fallas + mirar))
    print(f'\n{len(bases)} revisadas · {malas} con falla')
    return 1 if malas else 0


if __name__ == '__main__':
    sys.exit(main())
