#!/usr/bin/env python
# coding: utf-8

# # Método de la secante
# **Cálculo Numérico — Ingeniería Mecatrónica, UTM**
# 
# Encontrar la raíz de $f(x)=e^{-x}-x$ usando dos valores iniciales.
# 
# $$x_{i+1}=x_i-\frac{f(x_i)(x_i-x_{i-1})}{f(x_i)-f(x_{i-1})}$$
# $$\varepsilon_a=\left|\frac{x_{i+1}-x_i}{x_{i+1}}\right|100\%$$
# 
# La secante aproxima la derivada mediante dos puntos.

# In[1]:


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


# ## 1. Algoritmo

# In[2]:


def secante(f, x_ant, x_act, n_iter=4, valor_real=None, es=None):
    filas = []
    for i in range(1, n_iter+1):
        fa, fb = f(x_ant), f(x_act)
        if fb == fa:
            raise ZeroDivisionError('Los valores de f coinciden.')
        xn = x_act - fb*(x_act-x_ant)/(fb-fa)
        ea = error_aprox(xn, x_act)
        et = abs((valor_real-xn)/valor_real)*100 if valor_real else np.nan
        filas.append({'i':i, 'x_(i-1)':x_ant, 'x_i':x_act, 'f(x_(i-1))':fa,
                      'f(x_i)':fb, 'x_(i+1)':xn, 'εa (%)':ea, 'εt (%)':et})
        x_ant, x_act = x_act, xn
        if f(x_act)==0 or (es is not None and ea < es):
            break
    return x_act, filas


# ## 2. Ejemplo de clase: cuatro iteraciones desde 0 y 1

# In[3]:


raiz,filas=secante(f,0,1,n_iter=4,valor_real=VALOR_REAL)
display(pd.DataFrame(filas).set_index('i'))
print(f'Raíz: {raiz:.9f}')


# In[4]:


x=np.linspace(0,1,300)
plt.figure(figsize=(8,4.5)); plt.plot(x,f(x),label='f(x)'); plt.axhline(0,color='gray')
for r in filas:
    a,b,c=r['x_(i-1)'],r['x_i'],r['x_(i+1)']
    xx=np.linspace(min(a,b,c),max(a,b,c),60)
    plt.plot(xx,f(a)+(f(b)-f(a))/(b-a)*(xx-a),'--',label=f"Secante {r['i']}")
    plt.scatter(c,0,marker='x')
plt.xlabel('x'); plt.ylabel('f(x)'); plt.grid(alpha=.3); plt.legend(); plt.show()


# ## 3. Actividad 1: puntos iniciales 0.5 y 0.6

# In[5]:


raiz,filas=secante(f,.5,.6,n_iter=4,valor_real=VALOR_REAL)
display(pd.DataFrame(filas).set_index('i'))
print(f'Raíz: {raiz:.9f}')


# ## 4. Actividad 2: criterio de parada de 0.0001 %

# In[6]:


casos_s = {}
resumen_s = []
for a,b in [(0,1),(.5,.6)]:
    r,d = secante(f,a,b,n_iter=100,valor_real=VALOR_REAL,es=ES)
    nombre=f'Secante ({a}, {b})'; casos_s[nombre]=d
    print(nombre); display(pd.DataFrame(d).set_index('i'))
    resumen_s.append({'Método':nombre,'Iteraciones':len(d),'Raíz':r,'εa final (%)':d[-1]['εa (%)']})
display(pd.DataFrame(resumen_s))
assert [r['Iteraciones'] for r in resumen_s]==[5,4]


# ## 5. Actividad 3: comparación con falsa posición

# In[7]:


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


# In[8]:


raiz_fp, filas_fp = falsa_posicion(f,0,1,es=ES)
display(pd.DataFrame(filas_fp).set_index('i'))
print(f'Raíz: {raiz_fp:.9f}; iteraciones: {len(filas_fp)}')
assert len(filas_fp)==8


# In[9]:


def graficar_errores(casos, titulo):
    plt.figure(figsize=(8,4.5))
    for nombre, datos in casos.items():
        t=pd.DataFrame(datos)
        t=t[np.isfinite(t['εa (%)']) & (t['i']>0)]
        plt.semilogy(t['i'],t['εa (%)'].clip(lower=1e-14),'o-',label=nombre)
    plt.axhline(ES,color='gray',linestyle='--',label='Tolerancia')
    plt.xlabel('Iteración'); plt.ylabel('Error aproximado (%)')
    plt.title(titulo); plt.grid(alpha=.3,which='both'); plt.legend(); plt.tight_layout(); plt.show()

graficar_errores({**casos_s,"Falsa posición":filas_fp},"Comparación de convergencia")


# ## 6. Conclusión
# Con 0 y 1 se requieren 5 iteraciones y con 0.5 y 0.6 se requieren 4. Falsa posición necesita 8. Falsa posición conserva el extremo inferior 0 porque las aproximaciones tienen signo negativo y f(0) es positiva. La secante sustituye el punto más antiguo sin comprobar el signo, por lo que no garantiza mantener un intervalo que encierre la raíz.
