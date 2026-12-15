#!/usr/bin/env python
# coding: utf-8

# # Método de Newton-Raphson
# **Cálculo Numérico — Ingeniería Mecatrónica, UTM** · Texto base: Chapra & Canale, 7.ª ed., Cap. 6 (Ej. 6.3)
# 
# **Problema:** encontrar la raíz de
# 
# $$f(x) = e^{-x} - x$$
# 
# partiendo de $x_0 = 0$ y realizando **4 iteraciones**.
# 
# ## 1. Idea del método
# Se traza la **recta tangente** a $f(x)$ en el punto $x_i$; donde esa tangente corta al eje $x$ está la nueva aproximación $x_{i+1}$:
# 
# $$f'(x_i) = \frac{f(x_i) - 0}{x_i - x_{i+1}} \quad\Longrightarrow\quad \boxed{x_{i+1} = x_i - \frac{f(x_i)}{f'(x_i)}}$$
# 
# Error relativo aproximado (criterio de parada):
# 
# $$\varepsilon_a = \left|\frac{x_{i+1}-x_i}{x_{i+1}}\right|\cdot 100\,\%$$

# ## 2. Librerías

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

pd.set_option('display.float_format', lambda v: f'{v:.9f}')
from IPython.display import display


# ## 3. Función y su derivada
# Derivando analíticamente:
# 
# $$f(x) = e^{-x} - x \qquad\Longrightarrow\qquad f'(x) = -e^{-x} - 1$$
# 
# > Observe que $f'(x) < 0$ para todo $x$: la función es estrictamente decreciente, tiene **una sola raíz** y la tangente nunca es horizontal.

# In[2]:


def f(x):
    return np.exp(-x) - x

def df(x):
    return -np.exp(-x) - 1

print(f'f(0)  = {f(0):.4f}')
print(f"f'(0) = {df(0):.4f}")


# ## 4. Gráfica de la función (método gráfico)

# In[3]:


x = np.linspace(-0.5, 1.5, 300)
plt.figure(figsize=(7, 4))
plt.plot(x, f(x), label=r'$f(x)=e^{-x}-x$')
plt.axhline(0, color='k', lw=0.8)
plt.grid(alpha=0.3)
plt.xlabel('x'); plt.ylabel('f(x)')
plt.title('La raíz está cerca de x ≈ 0.57')
plt.legend(); plt.show()


# ## 5. Algoritmo de Newton-Raphson
# La función devuelve la raíz y una lista con los datos de cada iteración. Incluye una protección por si la derivada se anula (tangente horizontal).

# In[4]:


def newton_raphson(f, df, x0, n_iter=4, valor_real=None, es=None):
    """Aplica n_iter iteraciones de Newton-Raphson desde x0.
    Devuelve (raíz, filas) donde filas es una lista de diccionarios."""
    xi = x0
    filas = [{'i': 0, 'x_i': xi, 'f(x_i)': f(xi), "f'(x_i)": df(xi),
              'εa (%)': np.nan,
              'εt (%)': abs((valor_real - xi) / valor_real) * 100 if valor_real else np.nan}]

    for i in range(1, n_iter + 1):
        dfx = df(xi)
        if dfx == 0:
            print(f"f'(x) = 0 en x = {xi}: el método no puede continuar.")
            break
        x_nuevo = xi - f(xi) / dfx                      # fórmula de Newton-Raphson
        ea = abs((x_nuevo - xi) / x_nuevo) * 100 if x_nuevo != 0 else np.inf
        et = abs((valor_real - x_nuevo) / valor_real) * 100 if valor_real else np.nan
        filas.append({'i': i, 'x_i': x_nuevo, 'f(x_i)': f(x_nuevo), "f'(x_i)": df(x_nuevo),
                      'εa (%)': ea, 'εt (%)': et})
        xi = x_nuevo
        if es is not None and ea < es:
            break

    return xi, filas


# ## 6. Aplicación: $x_0 = 0$, 4 iteraciones
# El valor verdadero de la raíz, $x_r = 0.56714329$, se usa solo para calcular el error verdadero $\varepsilon_t$.

# In[5]:


VALOR_REAL = 0.56714329

raiz, filas = newton_raphson(f, df, x0=0, n_iter=4, valor_real=VALOR_REAL)

tabla = pd.DataFrame(filas).set_index('i')
display(tabla)
print(f'\nRaíz aproximada después de 4 iteraciones: x = {raiz:.9f}')


# ### Cálculo a mano de la primera iteración (para verificar en clase)
# 
# $$x_1 = x_0 - \frac{e^{-x_0}-x_0}{-e^{-x_0}-1} = 0 - \frac{e^{0}-0}{-e^{0}-1} = 0 - \frac{1}{-2} = 0.5$$
# 
# $$x_2 = 0.5 - \frac{e^{-0.5}-0.5}{-e^{-0.5}-1} = 0.5 - \frac{0.106531}{-1.606531} = 0.566311003$$
# 
# **Fíjese en la columna $\varepsilon_t$:** el número de cifras significativas correctas aproximadamente se **duplica** en cada iteración → *convergencia cuadrática*.

# ## 7. Visualización de las tangentes

# In[6]:


x = np.linspace(-0.1, 1.0, 300)
plt.figure(figsize=(8, 5))
plt.plot(x, f(x), 'b', lw=2, label=r'$f(x)=e^{-x}-x$')
plt.axhline(0, color='k', lw=0.8)

colores = ['tab:red', 'tab:orange', 'tab:green', 'tab:purple']
for k in range(len(filas) - 1):
    xi, xs = filas[k]['x_i'], filas[k + 1]['x_i']
    xt = np.linspace(min(xi, xs) - 0.05, max(xi, xs) + 0.05, 50)
    plt.plot(xt, f(xi) + df(xi) * (xt - xi), '--', color=colores[k], label=f'Tangente en $x_{k}$')
    plt.plot([xi, xi], [0, f(xi)], ':', color='gray')
    plt.plot(xi, f(xi), 'o', color=colores[k])
    plt.plot(xs, 0, 'x', color=colores[k], ms=9)

plt.ylim(-0.6, 1.1)
plt.grid(alpha=0.3); plt.xlabel('x'); plt.ylabel('f(x)')
plt.title('Newton-Raphson: cada tangente corta al eje x en la siguiente aproximación')
plt.legend(); plt.show()


# ## 8. Convergencia del error

# In[7]:


it = tabla.index[1:]
plt.figure(figsize=(7, 4))
plt.semilogy(it, tabla['εt (%)'][1:].clip(lower=1e-14), 'o-', label='εt (%) verdadero')
plt.semilogy(it, tabla['εa (%)'][1:], 's--', label='εa (%) aproximado')
plt.xticks(it); plt.grid(alpha=0.3, which='both')
plt.xlabel('Iteración'); plt.ylabel('Error (%) — escala log')
plt.title('Convergencia cuadrática de Newton-Raphson'); plt.legend(); plt.show()


# ## 9. Para practicar
# 1. Cambie el valor inicial a `x0 = 1` y luego a `x0 = -1`. ¿Cuántas iteraciones necesita?
# 2. Modifique la función para que se detenga cuando `εa < εs` con `εs = 0.0001 %` en lugar de un número fijo de iteraciones.
# 3. Compare con el resultado de falsa posición en $[0, 1]$: ¿cuál método converge más rápido?

# ## 10. Actividad 1: tres pruebas con valores iniciales distintos
# Se usan 0, 1 y −1 con cinco iteraciones fijas para comparar las aproximaciones. En la primera actualización desde −1, la raíz aproximada es cero y el error relativo no está definido; se indica infinito.

# In[8]:


for inicial in [0,1,-1]:
    r,d = newton_raphson(f,df,inicial,n_iter=5,valor_real=VALOR_REAL)
    print(f'x0={inicial}; raíz={r:.9f}')
    display(pd.DataFrame(d).set_index('i'))


# ## 11. Actividad 2: criterio de parada
# Se agrega el parámetro `es` a la función original. El ciclo se detiene cuando el error aproximado es menor que 0.0001 %, con un máximo de seguridad de 100 iteraciones.

# In[9]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
pd.set_option('display.float_format', lambda v: f'{v:.9f}')
VALOR_REAL = 0.56714329
ES = 0.0001  # porcentaje

def f(x):
    return np.exp(-x) - x

def df(x):
    return -np.exp(-x) - 1

def error_aprox(nuevo, anterior):
    return abs((nuevo-anterior)/nuevo)*100 if nuevo != 0 else np.inf

def error_verdadero(x):
    return abs((VALOR_REAL-x)/VALOR_REAL)*100


# In[10]:


casos_n = {}
resumen_n = []
for x0 in [0,1,-1]:
    r,d = newton_raphson(f,df,x0,n_iter=100,valor_real=VALOR_REAL,es=ES)
    nombre=f'Newton ({x0})'; casos_n[nombre]=d
    print(nombre); display(pd.DataFrame(d).set_index('i'))
    resumen_n.append({'Método':nombre,'Iteraciones':len(d)-1,'Raíz':r,'εa final (%)':d[-1]['εa (%)']})
display(pd.DataFrame(resumen_n))
assert [r['Iteraciones'] for r in resumen_n]==[4,4,5]


# In[11]:


def graficar_errores(casos, titulo):
    plt.figure(figsize=(8,4.5))
    for nombre, datos in casos.items():
        t=pd.DataFrame(datos)
        t=t[np.isfinite(t['εa (%)']) & (t['i']>0)]
        plt.semilogy(t['i'],t['εa (%)'].clip(lower=1e-14),'o-',label=nombre)
    plt.axhline(ES,color='gray',linestyle='--',label='Tolerancia')
    plt.xlabel('Iteración'); plt.ylabel('Error aproximado (%)')
    plt.title(titulo); plt.grid(alpha=.3,which='both'); plt.legend(); plt.tight_layout(); plt.show()

graficar_errores(casos_n,"Convergencia de Newton-Raphson")


# ## 12. Actividad 3: comparación con falsa posición en [0,1]

# In[12]:


def falsa_posicion(f, xl, xu, n_iter=100, es=None):
    if f(xl)*f(xu)>=0:
        raise ValueError('Se requiere cambio de signo.')
    filas = []
    anterior = None
    for i in range(1, n_iter+1):
        fl, fu = f(xl), f(xu)
        xr = xu - fu*(xl-xu)/(fl-fu)
        fr = f(xr)
        ea = np.nan if anterior is None else error_aprox(xr, anterior)
        filas.append({'i':i, 'xl':xl, 'xu':xu, 'x_r':xr, 'f(x_r)':fr,
                      'εa (%)':ea, 'εt (%)':error_verdadero(xr)})
        if fr==0 or (es is not None and ea < es):
            break
        if fl*fr<0:
            xu=xr
        else:
            xl=xr
        anterior=xr
    return xr, filas


# In[13]:


raiz_fp, filas_fp = falsa_posicion(f,0,1,es=ES)
display(pd.DataFrame(filas_fp).set_index('i'))
print(f'Raíz: {raiz_fp:.9f}; iteraciones: {len(filas_fp)}')
assert len(filas_fp)==8


# In[14]:


graficar_errores({**casos_n,"Falsa posición":filas_fp},"Comparación de métodos")


# ## 13. Conclusión
# Newton-Raphson requiere 4 iteraciones desde 0 y 1, y 5 desde −1. Falsa posición requiere 8 iteraciones. Newton converge más rápido para este problema, aunque necesita la derivada. Falsa posición conserva un intervalo que encierra la raíz.
