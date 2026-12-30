# Animar en varios hilos a la vez

Lee primero `METODO-PARA-HACER-MAS.md`. Esto es solo lo que cambia cuando hay más de un hilo.

## Reparto (número de `ejercicios-211.json`)
- 1 al 80: «Animar los ejercicios que faltan». También hace, de otros números, 133 hombre, 134 mujer y la corrección de 88 hombre.
- 81 al 145 y 146 al 211: un hilo cada uno.
- `AVANCE.csv` trae la columna «Hilo». Cada hilo cambia solo sus filas y lee el archivo otra vez justo antes de escribir.

## Preparar la máquina (unos 5 minutos)
```bash
pip install numpy opencv-python-headless scipy pillow
mkdir -p ~/w/g ~/w/q ~/w/r && cp -r /mnt/project-files/ejercicios-animados/metodo/programas ~/w/animar
export PYTHONPATH=~/w/animar
git clone --depth 1 https://github.com/analyticfitness-design/wellcore-exercise-gifs-v2 ~/w/banco
cp ~/w/banco/*.webp ~/w/g/          # 716 originales; si no están en la raíz, búscalos con find
```
Los programas traen rutas fijas a `/root/w/aud/g` (originales) y `/root/w/t3` (trabajo). Lo más fácil es hacer esos enlaces: `mkdir -p /root/w/aud /root/w/t3 && ln -s ~/w/g /root/w/aud/g`, y copiar los programas en `/root/w/t3`.

## Orden que ha funcionado
1. **Buscar quién presta la figura.** `python3 tira.py salida.jpg 3 nombre1 nombre2 …` pone cinco momentos de cada animación en una fila. Busca la misma persona haciendo un movimiento igual o casi igual. Muchas parejas se resuelven así, sin armar nada.
2. **Mirar el préstamo sobre magenta:** `python3 mag.py salida.jpg archivo.webp x0 y0 x1 y1 cuadros…`. Si el original está mal, no lo copies con el error.
3. **Arreglar.** `blancos.py entrada salida y0 [mínimo] [x0,x1,y1]` quita el fondo blanco encerrado. Dale siempre la zona: sin ella también se come el brillo de las pesas.
4. **Medir el salto al repetir:** `python3 salto.py carpeta nombre…`.
5. **GIF:** `a_gif.py`. Fondo transparente.
6. Dos revisiones. La segunda la hace alguien que no la hizo.

## Ejemplos completos para copiar
- `jalon.py`: la barra se había soltado de las manos. Se sigue el puño, se borra la barra vieja y se vuelve a poner detrás de la mano, con cable nuevo.
- `cuerda.py`: cambiar el agarre y dibujar la cuerda.
- `isometrica.py`: postura quieta con respiración y músculo que se enciende.
- `encoger.py`, `detras.py`, `tanda3.py`: barra, pesas y brazos.

## Trampas
- En unos 34 archivos «de hombre» sale Silvia. Mira la animación, no el nombre.
- Al borrar algo viejo cerca del cuerpo, compara la silueta con el original en **todos** los cuadros, también en el regreso.
- `quality=90, method=4, disposal=2` al guardar con Pillow. Nunca ffmpeg.

## Entregar
Cada tanda, en su rama y su pull request de `wellcore-exercise-gifs-v2`, con `.webp` y `.gif` del mismo nombre (los diez que solo existen en `.webp`, solo `.webp`). Autor WellCore Fitness, info@wellcorefitness.com, sin firma de IA. Los nombres exactos van al hilo «Integrar ejercicios nuevos en los constructores». Un ejercicio no aparece en la app hasta tener hombre y mujer aprobados.
