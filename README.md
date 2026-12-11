# MAML: análisis y réplica de sus experimentos

Monografía de la materia **Aprendizaje por Refuerzo** de la **Maestría en Explotación de Datos y Descubrimiento del Conocimiento** (Data Mining), Facultad de Ciencias Exactas y Naturales, Universidad de Buenos Aires.

- **Alumno:** Ignacio Monteros Domogalla
- **Docente:** Dr. Ing. César Caiafa
- **Fecha:** diciembre de 2026

El trabajo analiza el método MAML y replica sus experimentos con código propio en PyTorch. Además del código, el repositorio tiene todos los resultados de las corridas, las figuras, el informe en LaTeX y la presentación.

## El paper y el código original

> Chelsea Finn, Pieter Abbeel y Sergey Levine (2017). *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*. ICML 2017.
> [arXiv:1703.03400](https://arxiv.org/abs/1703.03400) · [PMLR, vol. 70](https://proceedings.mlr.press/v70/finn17a.html)

El PDF del paper está en la raíz del repositorio. Los autores publicaron dos repositorios, ambos con licencia MIT:

| Repositorio | Qué cubre | Versión usada |
|---|---|---|
| [github.com/cbfinn/maml](https://github.com/cbfinn/maml) | Regresión de sinusoides y clasificación (Omniglot, MiniImagenet). TensorFlow 1. | commit `a7f45f1` |
| [github.com/cbfinn/maml_rl](https://github.com/cbfinn/maml_rl) | Aprendizaje por refuerzo (navegación 2D y locomoción). rllab + TensorFlow 1. Incluye `icml/`, los datos con los que se dibujaron las Figuras 4 y 5. | commit `9c8e2eb` |

Ese código no está copiado en este repositorio: se descarga aparte (ver [Instalación](#instalación)).

## Entregables

| Archivo | Qué es |
|---|---|
| [`entrega/Monografia_MAML.pdf`](entrega/Monografia_MAML.pdf) | La monografía (PDF compilado de `informe/`) |
| [`presentacion/maml.pdf`](presentacion/maml.pdf) | La presentación (13 diapositivas) |
| [`presentacion/maml.html`](presentacion/maml.html) | La misma presentación en HTML (Reveal.js), con los videos |

## MAML en pocas palabras

Con cinco puntos de una curva nueva, una red entrenada desde cero puede pasar por esos puntos, pero no tiene forma de saber cómo sigue la curva. Si antes vio muchas curvas de la misma familia, puede usar esa experiencia.

MAML aprovecha esa experiencia de una manera concreta: **aprende desde dónde empezar**. Busca valores iniciales de los parámetros de la red tales que, con uno o pocos pasos de descenso por gradiente sobre los pocos datos de una tarea nueva, la red ya funcione bien en esa tarea. Para eso usa dos bucles:

- **Bucle interno (adaptación):** para cada tarea, se copia la red y se da un paso de gradiente con sus pocos datos.
- **Bucle externo (meta-entrenamiento):** se mide qué tan bien quedó cada copia adaptada en datos nuevos de su tarea, y se corrigen los parámetros iniciales para que la próxima adaptación salga mejor. Esa corrección deriva "a través" del paso interno, por lo que aparecen derivadas segundas.

**FOMAML** es la aproximación de primer orden: ignora esas derivadas segundas, por lo que es más barata. El paper muestra que en MiniImagenet rinde casi igual.

El método no depende de la arquitectura (de ahí *model-agnostic*): sirve para regresión, clasificación y aprendizaje por refuerzo. En refuerzo, cada paso de adaptación necesita **trayectorias nuevas**, porque los gradientes de política (REINFORCE) son *on-policy*: hay que volver a jugar con la política ya adaptada.

## Qué se replicó y qué se encontró

Se replicaron los cuatro problemas del paper que se pueden ejecutar. La regla fue copiar lo que dice el paper y, donde el paper no alcanza, completar con el código oficial. Cuando los dos no coinciden y eso cambia el resultado, se corrieron ambas versiones.

| Dominio (sección del paper) | Qué se corrió | Resultado principal |
|---|---|---|
| **Regresión de sinusoides** (sección 5.1; Fig. 2, 3 y 6; Tabla 2) | MAML, FOMAML, preentrenado y oráculo, 3 semillas. También el **código oficial sin cambios** en Docker (TF1), 3 corridas | El paso 1 se replica: MSE de 0,652 (PyTorch) y 0,694 (código oficial) contra 0,67 del paper. En los pasos 5 y 10 algunas tareas divergen, **también con el código de los autores**. |
| **Clasificación: Omniglot** (sección 5.2; Tabla 1) | Las 6 configuraciones de MAML (5 y 20 clases, 1 y 5 ejemplos, red convolucional y sin convoluciones) | Las 4 de 5 clases quedan a menos de 1,3 puntos del paper. Con 20 clases: −0,8 puntos (5 ejemplos) y −2,5 (1 ejemplo: 93,3 % contra 95,8 %). |
| **Clasificación: MiniImagenet** (sección 5.2) | No se replica | Las imágenes que usaron los autores no están publicadas. El informe resume los resultados del paper. |
| **Refuerzo: navegación 2D** (sección 5.3; Fig. 4; Tabla 4) | MAML, preentrenado, aleatorio y oráculo, más FOMAML y MAML con Adam; 3 semillas | Pasos 0 y 1 replicados (−11,00 contra −11,68). Con las 500 iteraciones del paper, TRPO achica la exploración de la política y 2 de 3 semillas se estancan en el paso 3; con las 100 iteraciones del código oficial se recupera la Tabla 4 (−3,16 contra −3,23). |
| **Refuerzo: locomoción MuJoCo** (sección 5.3; Fig. 5; Tabla 5) | Half-Cheetah y Ant, velocidad y dirección, con los valores del paper (`L1`) y del código (`L2`) | Se reproducen las 4 afirmaciones cualitativas del paper, incluido que el preentrenado rinde peor que una política al azar. En Ant, MAML iguala o supera los datos publicados. |

Además se hicieron **nueve experimentos propios**, numerados de E1 a E9, para ver cuándo funciona MAML y cuándo no:

| ID | Pregunta |
|---|---|
| E1 | MAML contra FOMAML: calidad, tiempo, memoria y tamaño real del término de segundo orden |
| E2 | Sinusoides fuera de distribución (entradas, amplitudes y fases no vistas) |
| E3 | Navegación 2D con metas fuera del cuadrado de entrenamiento |
| E4 | Sensibilidad a la cantidad de datos de prueba `K` |
| E5 | Sensibilidad al tamaño de paso de prueba `α` |
| E6 | Variabilidad entre semillas (hasta 10 por método) |
| E7 | Puntos de soporte en una sola mitad: ¿MAML infiere la otra? |
| E8 | `α` de entrenamiento 0,01 (paper) contra 0,001 (comando del código oficial) |
| E9 | Navegación 2D con 100 iteraciones y con los valores del código oficial |

**Conclusiones principales** (Sección 8 del informe):

1. MAML mejora con pocos pasos en los cuatro dominios, y la mejora se ve desde el primer paso.
2. Lo que pasa después del primer paso depende de detalles que el paper no fija del todo. MAML ajusta los parámetros iniciales a la escala del `α` de entrenamiento: si en la prueba se usa otro `α`, la adaptación se frena o diverge.
3. FOMAML es competitivo en navegación 2D y cuesta menos. Medido directamente, el término de segundo orden **no** es despreciable, aunque la dirección del gradiente se parece a la de MAML.
4. La diferencia entre semillas puede ser tan grande como la diferencia entre implementaciones: una sola corrida no alcanza para comparar diferencias chicas.
5. Las redes ReLU no extrapolan la periodicidad de las sinusoides fuera del rango entrenado. En navegación 2D, en cambio, el agente llega a metas fuera de la región de entrenamiento, aunque con menos éxito.

### Diferencias principales con el paper

- **PyTorch en lugar de TensorFlow 1**, y en refuerzo **Gymnasium + MuJoCo 4.1.0 en lugar de rllab + MuJoCo 1.31**, que ya no se pueden instalar. El meta-optimizador sigue siendo TRPO, como en el paper.
- **Navegación 2D:** el texto del paper dice recompensa `−distancia²`, pero el código y los datos publicados usan `−distancia`. Se corrieron las dos (`N1-*` y `N2-*`).
- **Locomoción:** las diferencias entre paper y código se corrieron como dos familias (`L1-*` paper, `L2-*` código).
- **Sinusoides:** las filas *multi-task* de la Tabla 2 no se replican (se citan como referencia publicada).
- **Omniglot y locomoción:** una semilla por configuración (por costo de cómputo).

## Estructura del repositorio

| Carpeta / archivo | Contenido |
|---|---|
| `src/maml/` | Implementación en PyTorch: paso interno funcional de MAML/FOMAML (`meta.py`), sinusoides, Omniglot, entorno de navegación 2D vectorizado, entornos MuJoCo, política gaussiana, *baseline* lineal, TRPO, evaluación y reportes |
| `scripts/` | Un script por corrida (`run_*.py`), por evaluación y reporte (`eval_*.py`), por medición (`medir_*.py`) y por video (`make_*_videos.py`). `run_oficial_tf1.py` ejecuta el código oficial en Docker |
| `configs/` | Un YAML por configuración (ID de corrida): todos los hiperparámetros de cada experimento |
| `colab/` | Cuadernos de Google Colab para Omniglot y locomoción |
| `results/` | Resultados de todas las corridas: `config.yaml`, `env.json` (versiones, GPU, fecha), `metrics.json`, `train.log`, modelos y valores crudos de la evaluación |
| `figures/` | Tablas (CSV y LaTeX) y figuras (PDF y PNG) del informe |
| `informe/` | Fuente LaTeX de la monografía |
| `presentacion/` | Presentación (Quarto + Reveal.js), recursos gráficos y videos de los agentes |
| `entrega/` | PDF final de la monografía |

**IDs de corrida.** Cada configuración tiene un ID, que es también el nombre de su YAML en `configs/` y de su carpeta en `results/`:

| Prefijo | Experimento | Carpeta de resultados |
|---|---|---|
| `S1-*` | Sinusoides: `MAML`, `FOMAML`, `PRE` (preentrenado), `ORACLE` | `results/01_sinusoides/` |
| `N0-*`, `N1-*`, `N2-*` | Navegación 2D: control rápido (`N0`), recompensa del paper (`N1`) y del código (`N2`) | `results/02_nav2d/` |
| `E1-*` … `E9-*` | Experimentos propios | `results/03_experimentos/` |
| `O1-*` | Omniglot: `5w1s` = 5 clases, 1 ejemplo; `-fc` = red sin convoluciones | `results/04_omniglot/` |
| `L0-*`, `L1-*`, `L2-*` | Locomoción: `C`/`A` = Half-Cheetah/Ant, `V`/`D` = velocidad/dirección | `results/06_locomocion/` |

## Instalación

Requisitos: Windows o Linux, [git](https://git-scm.com/) y [uv](https://docs.astral.sh/uv/) (instala Python 3.13 y todas las dependencias). Los comandos están en PowerShell; en Linux son iguales, salvo los bucles `foreach`.

```powershell
git clone https://github.com/idomogalla/maml_axr.git
cd maml_axr

# Elegir UNA opción, según la máquina (torch queda fijo en 2.14.1)
uv sync --extra cpu     # sin GPU NVIDIA
uv sync --extra cu130   # GPU NVIDIA con driver >= 580
uv sync --extra cu126   # GPU NVIDIA con driver más viejo (por ejemplo, Colab)
uv run python -c "import torch, mujoco; print(torch.__version__, torch.cuda.is_available(), mujoco.__version__)"
```

**Código de los autores.** Varias partes lo leen desde `Repositorio Paper/` (carpeta incluida en `.gitignore`): los modelos MuJoCo de Half-Cheetah y Ant, los datos publicados de las Figuras 4 y 5, y el código TF1 que se corre en Docker. Se descarga en las versiones usadas y sin conversión de fin de línea (los `.pkl` publicados se leen byte a byte):

```powershell
git clone -c core.autocrlf=false https://github.com/cbfinn/maml "Repositorio Paper/maml-master"
git clone -c core.autocrlf=false https://github.com/cbfinn/maml_rl "Repositorio Paper/maml_rl-master"
git -C "Repositorio Paper/maml-master" checkout a7f45f1
git -C "Repositorio Paper/maml_rl-master" checkout 9c8e2eb
```

**Docker** ([Docker Desktop](https://www.docker.com/products/docker-desktop/)) solo hace falta para correr el código oficial de sinusoides (imagen `tensorflow/tensorflow:1.15.5-py3`, se descarga sola).

## Cómo replicar

Todos los scripts:

- detectan solos el dispositivo (`cuda` si hay, si no `cpu`) y aceptan `--device cpu|cuda` para forzarlo;
- aceptan `--smoke`: la misma lógica con pocas iteraciones, para probar en CPU que todo anda. Las salidas de `--smoke` van a `results/smoke/` y `figures/smoke/` y no se versionan;
- guardan cada corrida en `results/<experimento>/<ID>/seed<N>/`. Si una corrida ya terminó, la evaluación la reusa en lugar de recalcularla.

Como `results/` ya tiene todas las corridas, **las tablas y figuras se pueden regenerar sin reentrenar** (ver [Regenerar tablas y figuras](#regenerar-tablas-y-figuras-sin-reentrenar)).

### Prueba rápida (CPU, pocos minutos)

```powershell
uv run python scripts/run_sinusoid.py --spec S1-MAML --smoke
uv run python scripts/run_nav2d.py --spec N1-MAML --smoke
uv run python scripts/prep_omniglot.py                        # descarga Omniglot a data/omniglot28.npz
uv run python scripts/run_omniglot.py --spec O1-5w1s --smoke
uv run python scripts/run_locomocion.py --spec L1-CD-MAML --smoke
```

### 1. Regresión de sinusoides (sección 5.1 del paper)

Corridas originales: RTX 4060 (unos 7 minutos por semilla de MAML) y el código oficial en Docker sobre CPU (hasta unos 70 minutos por corrida).

```powershell
$metodos = 'S1-MAML', 'S1-FOMAML', 'S1-PRE', 'S1-ORACLE'

# Nuestra traducción: 4 métodos x 3 semillas
foreach ($m in $metodos) { foreach ($s in 0..2) { uv run python scripts/run_sinusoid.py --spec $m --seed $s } }

# Código oficial de los autores, sin modificar, en Docker: 4 métodos x 3 corridas
foreach ($m in $metodos) { foreach ($c in 0..2) { uv run python scripts/run_oficial_tf1.py --spec $m --corrida $c } }

# Evaluación, tablas y figuras (_pytorch); después, las figuras del código oficial (_tf1 y _comparativa)
uv run python scripts/eval_sinusoid.py --specs S1-MAML S1-FOMAML S1-PRE S1-ORACLE
uv run python scripts/figuras_oficial_tf1.py --predecir
```

### 2. Navegación 2D (sección 5.3 del paper)

Corridas originales: RTX 4060, unos 3,5 minutos por semilla (500 iteraciones de TRPO).

```powershell
# Control rápido: la política aprende algo con cada recompensa
uv run python scripts/run_nav2d.py --spec N0-SANITY-N1
uv run python scripts/run_nav2d.py --spec N0-SANITY-N2

$metodos = 'N1-MAML', 'N1-FOMAML', 'N1-MAML-ADAM', 'N1-PRE', 'N1-RANDOM', 'N1-ORACLE',
           'N2-MAML', 'N2-PRE', 'N2-RANDOM', 'N2-ORACLE'
foreach ($m in $metodos) { foreach ($s in 0..2) { uv run python scripts/run_nav2d.py --spec $m --seed $s } }
uv run python scripts/eval_nav2d.py

# Opcional: videos de las trayectorias para la presentación
uv run python scripts/make_nav2d_videos.py
```

### 3. Omniglot (sección 5.2 del paper)

Corrida original: Google Colab con GPU NVIDIA L4, las 6 configuraciones en una sesión nocturna.

1. Abrir [`colab/omniglot.ipynb`](colab/omniglot.ipynb) en Colab y correr las celdas en orden. El cuaderno clona este repositorio, instala el entorno con uv, descarga Omniglot a Google Drive, calibra el tiempo y lanza la cola (`scripts/cola_omniglot.py`). Si Colab se desconecta, la cola sigue desde el último *checkpoint* guardado en Drive.
2. Copiar `MyDrive/maml_omniglot/results/` a `results/04_omniglot/` y correr:

```powershell
uv run python scripts/eval_omniglot.py
uv run python scripts/fig_omniglot_ejemplos.py
```

Sin Colab, la misma cola corre en una PC con GPU: `uv run python scripts/prep_omniglot.py` y después `uv run python scripts/cola_omniglot.py`.

### 4. Locomoción MuJoCo (sección 5.3 del paper)

Corrida original: Google Colab con GPU NVIDIA L4, unas **21 horas** para la semilla 0 de las 32 configuraciones. La física corre en CPU, así que importa la cantidad de núcleos.

```powershell
# Controles en la PC (CPU): compuerta rápida y física de la traducción
uv run python scripts/run_locomocion.py --spec L0-SANITY
uv run python scripts/fisica_locomocion.py
```

1. Abrir [`colab/locomocion.ipynb`](colab/locomocion.ipynb) y correr las celdas en orden (también clona `cbfinn/maml_rl` para los modelos MuJoCo). La cola es `scripts/cola_locomocion.py --semillas 0`.
2. Copiar `MyDrive/maml_locomocion/results/` a `results/06_locomocion/` y correr:

```powershell
uv run python scripts/eval_locomocion.py
uv run python scripts/make_locomotion_videos.py --workers 4   # videos de los robots
```

### 5. Experimentos propios (E1 a E9)

Casi todos reusan los modelos ya entrenados de los puntos 1 y 2. Los que entrenan modelos nuevos son E1, E6, E8 y E9. Las variantes `--tf1` y `run_oficial_tf1.py` necesitan Docker y las corridas oficiales del punto 1.

```powershell
# E1: MAML contra FOMAML
foreach ($m in 'E1-N2-FOMAML', 'E1-N2-FOMAML-100IT') { foreach ($s in 0..2) { uv run python scripts/run_nav2d.py --spec $m --seed $s } }
uv run python scripts/medir_costo_e1.py --dispositivos cuda
uv run python scripts/medir_gradientes_e1.py
uv run python scripts/eval_e1_fomaml.py

# E2: sinusoides fuera de distribución (nuestra traducción y código oficial)
uv run python scripts/eval_e2_ood_sinusoides.py
uv run python scripts/eval_e2_ood_sinusoides.py --tf1

# E3: navegación 2D con metas fuera del cuadrado
uv run python scripts/eval_e3_ood_nav2d.py

# E4 y E5: sensibilidad a K y a alpha en la prueba
uv run python scripts/eval_e4_k.py --dominio todos
uv run python scripts/eval_e5_alpha.py --dominio todos

# E9: navegación 2D con 100 iteraciones y con los valores del código
foreach ($m in 'E9-N2-100IT', 'E9-N2-COD') { foreach ($s in 0..2) { uv run python scripts/run_nav2d.py --spec $m --seed $s } }
uv run python scripts/eval_e9_nav2d.py

# E6: semillas 3 a 9 (las semillas 0 a 2 son las corridas S1-MAML, N2-MAML y E9-N2-100IT)
foreach ($s in 3..9) {
    uv run python scripts/run_nav2d.py --spec E6-N2-MAML --seed $s
    uv run python scripts/run_nav2d.py --spec E6-N2-100IT --seed $s
    uv run python scripts/run_sinusoid.py --spec E6-S1-MAML --seed $s
}
uv run python scripts/eval_e6_semillas.py

# E7: puntos de soporte en una sola mitad
uv run python scripts/eval_e7_mitad.py
uv run python scripts/eval_e7_mitad.py --tf1

# E8: alpha de entrenamiento 0.001 (traducción y código oficial) y pruebas cruzadas
foreach ($m in 'E8-MAML', 'E8-FOMAML') { foreach ($s in 0..2) { uv run python scripts/run_sinusoid.py --spec $m --seed $s } }
foreach ($m in 'E8-MAML', 'E8-FOMAML') { foreach ($c in 0..2) {
    uv run python scripts/run_oficial_tf1.py --spec $m --corrida $c
    uv run python scripts/run_oficial_tf1.py --spec $m --corrida $c --solo-test --alpha-test 0.01 --salida results/03_experimentos/E8/oficial_tf1/test_alpha_0.01
} }
foreach ($m in 'S1-MAML', 'S1-FOMAML') { foreach ($c in 0..2) {
    uv run python scripts/run_oficial_tf1.py --spec $m --corrida $c --solo-test --alpha-test 0.001 --salida results/03_experimentos/E8/oficial_tf1/test_alpha_0.001
} }
uv run python scripts/eval_e8_alpha_entrenamiento.py
```

E4 y E5 también evalúan otros `K` y `α` con el código oficial (solo prueba, sin reentrenar). Para E4:

```powershell
foreach ($c in 0..2) {
    uv run python scripts/run_oficial_tf1.py --spec S1-MAML --corrida $c --solo-test --k 1 2 40 --alpha-test 0.01 --salida results/03_experimentos/E4/sinusoides/tf1
    uv run python scripts/run_oficial_tf1.py --spec S1-FOMAML --corrida $c --solo-test --k 1 2 40 --alpha-test 0.01 --salida results/03_experimentos/E4/sinusoides/tf1
    uv run python scripts/run_oficial_tf1.py --spec S1-PRE --corrida $c --solo-test --k-alpha 1:0.01 2:0.01 40:0.02 --salida results/03_experimentos/E4/sinusoides/tf1
}
```

Para E5 es el mismo comando con `--k 5 10 20 --alpha-test <α> --salida "results/03_experimentos/E5/sinusoides/tf1/alpha_<α>"`, con `α` en 0.0001, 0.001, 0.005, 0.02 y 0.05 (en el oráculo, también 0).

### Regenerar tablas y figuras sin reentrenar

Con los resultados ya guardados en `results/`, estos comandos vuelven a armar las tablas y figuras de `figures/` sin entrenar de nuevo:

```powershell
uv run python scripts/eval_sinusoid.py
uv run python scripts/eval_nav2d.py
uv run python scripts/eval_omniglot.py
uv run python scripts/eval_locomocion.py
uv run python scripts/eval_e1_fomaml.py
uv run python scripts/eval_e2_ood_sinusoides.py --solo-reporte
uv run python scripts/eval_e3_ood_nav2d.py --solo-reporte
uv run python scripts/eval_e4_k.py --dominio todos --solo-reporte
uv run python scripts/eval_e5_alpha.py --dominio todos --solo-reporte
uv run python scripts/eval_e6_semillas.py
uv run python scripts/eval_e7_mitad.py --solo-reporte
uv run python scripts/eval_e8_alpha_entrenamiento.py --solo-reporte
uv run python scripts/eval_e9_nav2d.py
```

### Informe y presentación

```powershell
# Monografía: necesita LaTeX con latexmk y biber (por ejemplo, MiKTeX)
.\informe\compilar.ps1          # compila informe/main.tex y copia el PDF a entrega/

# Presentación: necesita Quarto; el PDF se imprime con Chrome mediante Playwright
uv run python presentacion/preparar_figuras.py
quarto render presentacion/maml.qmd
uv run --with playwright python presentacion/exportar_pdf.py
```

## Reproducibilidad

- Cada corrida guarda `config.yaml` (la configuración usada), `env.json` (versiones de Python y de las librerías, dispositivo, GPU y fecha) y `train.log`.
- Las semillas fijan `random`, `numpy` y `torch`. Las tareas y el ruido se sortean con generadores en CPU, así que una misma semilla produce las mismas tareas en CPU y en GPU. Aun así, los números pueden variar un poco entre CPU y GPU.
- La evaluación usa un conjunto fijo de tareas de prueba, sorteado con una semilla distinta de la de entrenamiento e igual para todos los métodos que se comparan.
- Los resultados se informan como media ± intervalo de confianza del 95 % sobre las tareas de prueba (y entre semillas, cuando hay tres o más).
- El código oficial de TF1 no fija semillas: por eso sus corridas se numeran (`--corrida`) en lugar de llevar semilla.
