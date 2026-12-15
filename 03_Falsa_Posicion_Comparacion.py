#!/usr/bin/env python
# coding: utf-8

# # Falsa posición y comparación de métodos
# **Cálculo Numérico — Ingeniería Mecatrónica, UTM**
# 
# Encontrar la raíz de $f(x)=e^{-x}-x$ en $[0,1]$.
# 
# $$x_r=x_u-\frac{f(x_u)(x_l-x_u)}{f(x_l)-f(x_u)}$$
# 
# Como $f(0)>0$ y $f(1)<0$, se conserva un intervalo con cambio de signo. El error aproximado de la primera iteración no está definido porque no existe una aproximación anterior.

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


# ## 1. Algoritmo y resultados

# In[2]:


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


# In[3]:


raiz_fp, filas_fp = falsa_posicion(f,0,1,es=ES)
display(pd.DataFrame(filas_fp).set_index('i'))
print(f'Raíz: {raiz_fp:.9f}; iteraciones: {len(filas_fp)}')
assert len(filas_fp)==8


# In[4]:


x=np.linspace(0,1,300)
plt.figure(figsize=(8,4.5)); plt.plot(x,f(x),label='f(x)'); plt.axhline(0,color='gray')
for r in filas_fp[:4]:
    a,b,c=r['xl'],r['xu'],r['x_r']
    xx=np.linspace(a,b,60)
    plt.plot(xx,f(a)+(f(b)-f(a))/(b-a)*(xx-a),'--',label=f"Iteración {r['i']}")
    plt.scatter(c,0,marker='x')
plt.xlabel('x'); plt.ylabel('f(x)'); plt.grid(alpha=.3); plt.legend(); plt.show()


# ## 2. Comparación con Newton-Raphson y secante

# In[5]:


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


# In[6]:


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


# In[7]:


casos_n = {}
resumen_n = []
for x0 in [0,1,-1]:
    r,d = newton_raphson(f,df,x0,n_iter=100,valor_real=VALOR_REAL,es=ES)
    nombre=f'Newton ({x0})'; casos_n[nombre]=d
    print(nombre); display(pd.DataFrame(d).set_index('i'))
    resumen_n.append({'Método':nombre,'Iteraciones':len(d)-1,'Raíz':r,'εa final (%)':d[-1]['εa (%)']})
display(pd.DataFrame(resumen_n))
assert [r['Iteraciones'] for r in resumen_n]==[4,4,5]


# In[8]:


casos_s = {}
resumen_s = []
for a,b in [(0,1),(.5,.6)]:
    r,d = secante(f,a,b,n_iter=100,valor_real=VALOR_REAL,es=ES)
    nombre=f'Secante ({a}, {b})'; casos_s[nombre]=d
    print(nombre); display(pd.DataFrame(d).set_index('i'))
    resumen_s.append({'Método':nombre,'Iteraciones':len(d),'Raíz':r,'εa final (%)':d[-1]['εa (%)']})
display(pd.DataFrame(resumen_s))
assert [r['Iteraciones'] for r in resumen_s]==[5,4]


# In[9]:


tabla=pd.DataFrame(resumen_n+resumen_s+[{'Método':'Falsa posición [0,1]','Iteraciones':len(filas_fp),'Raíz':raiz_fp,'εa final (%)':filas_fp[-1]['εa (%)']}])
display(tabla)
assert tabla['Iteraciones'].tolist()==[4,4,5,5,4,8]


# In[10]:


def graficar_errores(casos, titulo):
    plt.figure(figsize=(8,4.5))
    for nombre, datos in casos.items():
        t=pd.DataFrame(datos)
        t=t[np.isfinite(t['εa (%)']) & (t['i']>0)]
        plt.semilogy(t['i'],t['εa (%)'].clip(lower=1e-14),'o-',label=nombre)
    plt.axhline(ES,color='gray',linestyle='--',label='Tolerancia')
    plt.xlabel('Iteración'); plt.ylabel('Error aproximado (%)')
    plt.title(titulo); plt.grid(alpha=.3,which='both'); plt.legend(); plt.tight_layout(); plt.show()

graficar_errores({**casos_n,**casos_s,'Falsa posición':filas_fp},'Convergencia de los tres métodos')
plt.figure(figsize=(8,4)); plt.barh(tabla['Método'],tabla['Iteraciones']); plt.gca().invert_yaxis(); plt.xlabel('Iteraciones'); plt.title('Comparación con la misma tolerancia'); plt.tight_layout(); plt.show()


# ## 3. Conclusión
# Todos los métodos llegan aproximadamente a 0.56714329. Los casos más rápidos necesitan cuatro iteraciones, frente a ocho de falsa posición. La rapidez depende de los puntos iniciales y la función. El valor verdadero se utiliza solo para calcular el error verdadero.
