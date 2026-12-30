# Método para hacer más ejercicios
**Se lee antes de crear o corregir una animación de la biblioteca.** Es la forma vigente desde el 29-dic-2026. La ficha biomecánica y la lista de revisión siguen en `GUIA-PARA-ANIMAR-EJERCICIOS.md`; en cómo se hacen las figuras, manda este archivo.

Pedido de Daniel (29-dic-2026, 9:14 p. m., por voz): «anotar cómo se está haciendo el método y el nivel y el desarrollo de los ejercicios para que cuando necesitemos en un futuro hacer más, ya sirva de esta forma».

## 1. El nivel que se exige
Palabras de Daniel: «que la animación quede bien hecha, perfectamente bien hecha, que muestre bien sectorizado el ejercicio, que aparezca tanto Dan como Silvia» · «Que sean iguales a como se ve el Dan y Silvia» · «todas las tandas estén bien».

Una animación pasa solo si cumple todo esto:

| Qué | Cómo se comprueba |
|---|---|
| Es el ejercicio correcto, de inicio a fin | Ficha con fuente abierta; mirar todos los momentos, no el nombre del archivo |
| Es Dann o Silvia, y existen las dos versiones | Comparar con un cuadro de la app. En 34 archivos de hombre sale Silvia |
| El músculo encendido es el que trabaja, y no se apaga | Hoja de 20 momentos |
| Máquina, barra y cable completos en todos los momentos | Ampliar el equipo en 4 a 8 momentos |
| Sin trozos blancos, bordes rotos, manos borrosas ni piezas que aparecen y desaparecen | Ampliar manos, codos, rodillas, ropa y tenis |
| Sin logo de otra marca | Ampliar tenis, short y top |
| Se repite sin salto, también el rojo | `hoja20.py`: el salto mayor queda por debajo de unas 2 veces el normal |
| Fondo transparente limpio en oscuro y en claro | La misma hoja alterna los dos fondos |

Medida de las nuevas: 560 × 752, fondo transparente, 96 momentos en 4 segundos (24 por segundo), WebP. Las corregidas conservan el tamaño y el tiempo que ya tenían.

## 2. Con qué se hace
Con Claude y programas de imagen en Python, a partir de los cuadros que ya tiene la biblioteca. **Sin ChatGPT, Codex ni Higgsfield** (Daniel, 29-dic: «Las animaciones las vas a hacer con Cloud como las estás haciendo»). Así la figura ya es Dann o Silvia y no hay que imitarla.

## 3. Primero se escoge el camino
| Caso | Camino | Ejemplo |
|---|---|---|
| El movimiento está bien, pero algo se ve mal | **Corregir** solo esa parte | sentadilla con barra, mujer |
| Solo una mitad del movimiento está bien | Usar la mitad buena de ida y de vuelta | curl con mancuerna, mujer |
| La figura está bien y la máquina se rompe | Tomar la máquina de otra animación, dejarla quieta detrás y dibujar el cable | apertura posterior en polea, mujer |
| El ejercicio no existe, pero hay poses parecidas | **Armarlo**: cuerpo de una animación, brazo, pie o equipo de otra del mismo personaje | encogimientos, patada con superband |
| En el original la articulación casi no se mueve | No se corrige: se arma de nuevo | tríceps press, hombre |

## 4. Paso a paso
1. **Ficha.** Postura inicial y final, músculo y fuente. Sin fuente no se anima.
2. **Mirar el original** con `hoja.py` (lleva cuadrícula para leer posiciones) y anotar cada defecto.
3. **Escoger el camino** de la tabla anterior y las animaciones que prestan piezas.
4. **Separar en capas**, de atrás hacia adelante: máquina quieta, peso y cable, cuerpo, mano o barra, músculo encendido.
5. **Mover.** Las posiciones se anotan en 5 a 9 momentos y el programa calcula los demás. Lo rígido (barra, disco, máquina) no se deforma nunca.
6. **Encender el músculo** al final, sobre la piel, y que suba con el esfuerzo.
7. **Limpiar:** blancos encerrados, logos y bordes.
8. **Primera revisión**, del que la hizo: hoja de 20 momentos y ampliaciones. Se corrige y se repite solo esa.
9. **Segunda revisión**, de alguien que no la hizo, con la tabla de la sección 1.
10. **Cruzar con la lista** (`inventario/AVANCE.csv`): ejercicio, hombre, mujer y estado. Una tanda no se cierra si falta una de las dos versiones o si no se escribió por qué.
11. **Entregar:** WebP, GIF y portada en un pull request del banco. El computador lo une, genera las portadas en la app y mira el ejercicio ahí.
12. **Pasar los nombres** exactos a quien integra constructores e instrucciones. Los cinco lugares de registro: `.claude/rules/gifs-ejercicios.md`.

## 5. Los programas (`scripts/ejercicios/animar/`)
| Para | Programa |
|---|---|
| Ver momentos con cuadrícula | `hoja.py` |
| Ampliar una zona en varios momentos | `cerca.py`; comparar varias animaciones, `par.py` |
| Hoja de 20 momentos y salto al repetir | `hoja20.py` |
| Leer, guardar, devolver piezas borradas, quitar y poner el rojo | `reparar.py` |
| Quitar logos | `logo.py` |
| Blancos encerrados, cables y rojo que salta | `revision_final.py` |
| Bordes limpios | `orilla.py` |
| Torre y polea quietas | `torre_jalon.py` |
| Banda elástica | `banda.py` |
| Barra o mancuernas con brazos rectos | `encoger.py` |
| Ejemplos completos para copiar | `tanda2.py`, `tanda3.py` (cable, media ida y vuelta, piel, barra) |
| Figura armada con piezas sueltas | `remo.py` y compañía, `patada-superband/`, `elevacion-colgado/` |
| Pasar a GIF sin titileo | `a_gif.py` |

Los originales se bajan a una carpeta `g/` y lo nuevo sale en `r/`. Pocas descargas a la vez: con muchas, el servidor las rechaza.

## 6. Lo que ya falló y cómo se resuelve
| Falla | Solución |
|---|---|
| El peso de la torre se parte en dos al subir | Tomar el peso completo del cuadro que se mueve y dejar quieto solo el marco |
| Al quitar un cable se corta la torre | Borrar solo lo oscuro y delgado, no toda la franja |
| El cable pasa de la mano o termina antes | Anotar el puño a mano en los momentos en que el codo está más lejos que la mano |
| La mano se sale del cuadro | Medir el punto más lejano antes de escoger el tamaño |
| Un pedazo de barra pegado deja una punta suelta | Tomar la barra del mismo momento, no de uno fijo |
| Rojo en el pecho, el muslo o el antebrazo | Quitarlo primero y después encender solo el músculo de la ficha |
| La mano se vuelve borrosa | El rojo nunca toca las manos |
| Pierna con el músculo por dentro a la vista | `piel()` de `tanda3.py`, sin tapar el tatuaje de Silvia |
| Quitar un logo deja puntos en el borde del escote | Marcar el logo a mano en cada momento y rellenar solo ese círculo |
| La rodilla o el banco se deshacen a mitad del recorrido | Lo que no se mueve sale siempre del mismo momento bueno |
| Una costura entre el brazo movido y el cuerpo | Silueta completa por detrás y borde suave solo en la piel, nunca en la ropa negra |
| Se dio por buena con una mirada rápida | En la tanda 2 así pasaron 5 malas. Siempre las dos revisiones |

De la tanda 3:
- **Los huecos por dentro no se ven sobre fondo claro.** Antes de mandar a la segunda revisión, mira cada cuadro sobre magenta con `mag.py`. Los tenis blancos son los que más se vacían; se rellenan poniendo detrás su silueta en gris claro (`punteras`, en `tanda3.py`).
- **Un retoque puede dañar lo que estaba bien.** Después de cada retoque, compara la zona con la versión anterior y no solo el defecto que arreglabas.
- **Las partes quietas se copian de un cuadro bueno a todos** (pierna, tenis, banco, poste). Mira antes que ese cuadro esté bueno de verdad.
- **El borde de un objeto redondo se recorta con una curva trazada**, no por color: por color queda mordido.
- **Si la postura de base está mal, no se repara: se busca otro ángulo del catálogo.** La barra detrás del cuerpo se armó con la vista de espalda del encogimiento con barra (`detras.py`), y el segundo disco es el primero, más pequeño y sin el tubo.
- **La sombra bajo los tenis no se borra de un tajo**, porque se ve el corte: se difumina.

De la tanda 4:
- **Una máquina de otra persona se puede usar con el cuerpo de Dann.** Se busca con `tira.py` a la misma persona haciendo el mismo gesto, se voltea y se inclina con una malla (`remo_banco_h.py`).
- **La vista manda sobre el agarre.** En un agarre supino visto de espalda no se ven los nudillos. Si se ven, el agarre está mal y no se entrega.
- **El tirón del bucle en un curl** se quita repartiendo la diferencia entre el primer y el último momento (`corr4.py h`).
- **Revisa que la nueva no sea copia exacta de otra del catálogo**, por ejemplo curl simultáneo y curl alternado.
- Con 8 a 12 momentos buenos, RIFE hace los 96 (`24-CUADROS-Y-CUERPOS-ARMADOS.md`). Se instala con `apt-get update`, `mesa-vulkan-drivers`, y la carpeta `rife-v4.6` dentro de `models/` del paquete.

## 7. Tiempo
Medido en la tanda 4 (30-dic-2026), con revisiones y arreglos incluidos: de 10 a 15 minutos por animación nueva y unos 5 por corrección. Es una medida corta, de once animaciones; se vuelve a medir en cada tanda.

## 8. Al terminar cada tanda
Se actualizan `inventario/AVANCE.csv`, la sección 6 si apareció una falla nueva, y `RELEVO.md`. Lo aprendido se escribe el mismo día.
