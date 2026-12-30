# Dos cosas que aceleran las nuevas (hilo 81 a 145, 29-dic-2026)
**1. De 8 a 12 cuadros buenos salen 96 momentos reales.** `programas/vfi.py` calcula los intermedios con RIFE 4.6, un programa libre que corre en el procesador de la nube (no es ChatGPT, Codex ni Higgsfield). El flujo óptico de OpenCV rompía brazos y ropa; este no.
- Instalar: `pip install --no-deps rife-ncnn-vulkan-python-tntwise`, `apt-get install mesa-vulkan-drivers libvulkan1`, clonar `https://github.com/nihui/rife-ncnn-vulkan` y copiar `models/rife-v4.6` a la carpeta `models/` del paquete instalado.
- Se escogen los cuadros limpios de medio recorrido, ordenados de inicio a fin (pueden venir de la ida y de la vuelta), y `sale()` de `t81.py` hace ida, pausa, regreso, 560×752, 96 momentos y 4 s. Tarda de 1 a 3 minutos.
- Pasa dos veces, sobre fondo claro y oscuro, y de ahí saca la transparencia.
- Si entre dos cuadros la mano salta más de unos 40 píxeles, falta un cuadro en medio: se busca en la otra mitad del recorrido.

**2. Un cuerpo de una animación sobre las piernas de otra.** Ejemplos en `t81.py`: `i128m` (Silvia de pie sobre las piernas de la sentada) e `i118` (Dann sentado sobre las piernas de otro de pie, volteadas). Se mide cintura, hombro y cabeza en las dos, se escala igual y se corta donde la tela es negra o el abdomen liso. El tono de la piel se iguala con la mediana.

`ver.py salida.jpg archivo.webp columnas x0 y0 x1 y1 0-34:3` muestra los momentos sobre magenta: ahí se ven los huecos.
