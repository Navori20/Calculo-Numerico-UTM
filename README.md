# Métodos numéricos — Cálculo Numérico, UTM

Solución de $f(x)=e^{-x}-x$ mediante tres métodos. Los cuadernos incluyen tablas, gráficas y conclusiones.

- [Newton-Raphson](01_Newton_Raphson.ipynb): tres valores iniciales, criterio de parada y comparación.
- [Secante](02_Metodo_Secante.ipynb): dos pares iniciales y comparación.
- [Falsa posición](03_Falsa_Posicion_Comparacion.ipynb): análisis comparativo de los tres métodos.

## Resultados
Tolerancia: 0.0001 % de error aproximado. Raíz de referencia: 0.56714329.

| Método | Inicio | Iteraciones |
|---|---|---:|
| Newton | 0 | 4 |
| Newton | 1 | 4 |
| Newton | -1 | 5 |
| Secante | 0, 1 | 5 |
| Secante | 0.5, 0.6 | 4 |
| Falsa posición | [0,1] | 8 |

## Ejecución
Abrir los archivos `.ipynb` en Google Colab o Jupyter y ejecutar todas las celdas. Los archivos `.py` contienen el código exportado. Para ejecución local: `pip install -r requirements.txt` y `python 01_Newton_Raphson.py` (o el archivo correspondiente).

## Referencia
Material de clase: cuaderno Newton-Raphson y capturas de secante. Texto base indicado: Chapra y Canale, *Métodos numéricos para ingenieros*, 7.ª edición, capítulo 6.
