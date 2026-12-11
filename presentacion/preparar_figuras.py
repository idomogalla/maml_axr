"""Regenera las ilustraciones y pósters de la exposición con paleta cálida."""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "recursos"

# Paleta cálida coherente con estilo.css
INK = "#2a201a"
MUTED = "#665548"
TERRACOTTA = "#b84422"
AMBER = "#c27b14"
OLIVE = "#4b6b42"
PALE = "#efe3d0"
GRID = "#e4d8c7"
SPINE = "#b8a693"


def comma_fmt(val, _pos=None):
    if abs(val) < 1e-12:
        return "0"
    s = f"{val:g}".replace(".", ",").replace("-", "−")
    return s


def comma_fmt_1d(val, _pos=None):
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) < 1e-9:
        return f"{int(round(val))}".replace("-", "−")
    return f"{val:.1f}".replace(".", ",").replace("-", "−")


def style_ax(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(SPINE)
    ax.tick_params(length=3, colors=INK, labelsize=11)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot(size, grid_axis="y"):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    style_ax(ax, grid_axis=grid_axis)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / (name + ".svg"), transparent=True, metadata={"Date": None})
    plt.close(fig)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sinusoides():
    def load(method):
        q = read_json(ROOT / "results/01_sinusoides" / method / "seed0/metrics.json")["qualitative"]
        return np.array(q["grid"]), next(t for t in q["tasks"] if t["name"] == "fig2_k5")

    grid, task = load("S1-MAML")
    _, pre = load("S1-PRE")
    target = np.array(task["target"])
    pred_maml = np.array(task["predictions"]["5"]["1"])
    pred_pre = np.array(pre["predictions"]["5"]["1"])

    # Portada: sin recortes
    fig, ax = plt.subplots(figsize=(4.8, 3.25))
    ax.fill_between(grid, target, pred_maml, color=PALE, alpha=0.85)
    ax.plot(grid, target, "--", color=INK, lw=1.8)
    ax.plot(grid, pred_maml, color=TERRACOTTA, lw=3.0)
    ax.scatter(task["x"][:5], task["y"][:5], color=AMBER, edgecolor=INK, lw=0.9, s=46, zorder=5)
    ymin = min(target.min(), pred_maml.min()) - 0.35
    ymax = max(target.max(), pred_maml.max()) + 0.35
    ax.set(xlim=(-5.1, 5.1), ylim=(ymin, ymax))
    ax.axis("off")
    fig.subplots_adjust(0.02, 0.04, 0.98, 0.96)
    save(fig, "portada")

    # Slide 1 (apoyo) y Slide 4 (ajuste) — sin recortar la curva de MAML
    ymin_fit = min(-2.8, float(pred_maml.min()) - 0.25)
    ymax_fit = max(2.8, float(pred_maml.max()) + 0.25)
    for name in ("apoyo", "ajuste"):
        fig, ax = plot((6.8, 3.85))
        ax.axvspan(-5, 0, color=PALE, alpha=0.65, zorder=0)
        if name == "apoyo":
            ax.text(-2.5, 0.0, "Mitad sin datos", ha="center", va="center",
                    fontsize=12.5, color=MUTED, style="italic")
        else:
            ax.plot(grid, target, "--", lw=2.0, color=INK, label="Función real")
            ax.plot(grid, pred_maml, lw=3.0, color=TERRACOTTA, label="MAML (1 paso)")
            ax.plot(grid, pred_pre, lw=2.4, color=AMBER, label="Preentrenado (1 paso)")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3,
                      frameon=False, fontsize=11)
        ax.scatter(task["x"][:5], task["y"][:5], color=INK, s=50, zorder=6, clip_on=False)
        ax.set(
            xlim=(-5.15, 5.15),
            ylim=(ymin_fit, ymax_fit),
            xticks=[-5, -2.5, 0, 2.5, 5],
            yticks=[-3, -1.5, 0, 1.5, 3],
            xlabel="Entrada x",
            ylabel="Salida y",
        )
        ax.xaxis.set_major_formatter(FuncFormatter(comma_fmt_1d))
        ax.yaxis.set_major_formatter(FuncFormatter(comma_fmt_1d))
        save(fig, name)


def maml_esquema():
    """Esquema geométrico intuitivo de MAML en espacio de parámetros (Slide 2)."""
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    # Trayectoria del meta-entrenamiento (lazo externo)
    xs = np.array([1.2, 2.6, 4.3, 5.8])
    ys = np.array([1.4, 2.6, 3.4, 4.1])
    ax.plot(xs, ys, color=AMBER, lw=3.2, solid_capstyle="round", zorder=2)
    for i in range(len(xs) - 1):
        arr = FancyArrowPatch((xs[i], ys[i]), (xs[i + 1], ys[i + 1]),
                              arrowstyle="-|>", mutation_scale=15,
                              color=AMBER, lw=2.2, shrinkA=6, shrinkB=9, zorder=3)
        ax.add_patch(arr)

    ax.scatter(xs[0], ys[0], s=80, color=MUTED, zorder=4)
    ax.text(xs[0] - 0.1, ys[0] - 0.58, "Inicialización\nal azar", ha="center",
            va="top", fontsize=10.5, color=MUTED)

    ax.scatter(xs[-1], ys[-1], s=170, color=TERRACOTTA, edgecolor=INK, lw=1.4, zorder=6)
    ax.text(xs[-1] - 0.35, ys[-1] + 0.42, "θ", fontsize=20, fontweight="bold",
            color=TERRACOTTA, ha="right", va="bottom")
    ax.text(2.9, 1.9, "Lazo externo\n(corrige θ sobre muchas tareas)", fontsize=10.5,
            color=AMBER, fontweight="bold", ha="left", va="top")

    # Tres pasos internos desde theta hacia tareas 1, 2 y 3
    targets = [
        (8.4, 6.4, "θ′₁", "Tarea 1"),
        (8.9, 4.2, "θ′₂", "Tarea 2"),
        (7.9, 1.8, "θ′₃", "Tarea 3"),
    ]
    for tx, ty, sym, label in targets:
        arr = FancyArrowPatch((xs[-1], ys[-1]), (tx, ty),
                              arrowstyle="-|>", mutation_scale=15,
                              color=TERRACOTTA, lw=2.2, ls="--",
                              shrinkA=10, shrinkB=10, zorder=4)
        ax.add_patch(arr)
        ax.scatter(tx, ty, s=115, color=PALE, edgecolor=TERRACOTTA, lw=2.2, zorder=5)
        ax.text(tx + 0.25, ty + 0.12, sym, fontsize=14, fontweight="bold",
                color=INK, ha="left", va="bottom")
        ax.text(tx + 0.25, ty - 0.16, label, fontsize=10, color=MUTED, ha="left", va="top")

    ax.text(5.2, 7.25, "Lazo interno\n(1 paso con K ejemplos)", fontsize=10.5,
            color=TERRACOTTA, fontweight="bold", ha="center", va="center")

    fig.subplots_adjust(0.02, 0.02, 0.98, 0.98)
    save(fig, "maml_esquema")


def sinusoides_e8():
    """Slide 5: comparación contra Tabla 2 y divergencias de la matriz 2x2 (E8)."""
    rows = {}
    with (ROOT / "figures/03_experimentos/E8/tab_e8_2x2.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["tipo"] == "metricas" and r["protocolo"] == "oficial" and r["metodo"] == "MAML" and r["k"] == "5" and r["corrida"] == "todas":
                key = (r["codigo"], r["alpha_train"], r["alpha_test"], int(r["paso"]))
                rows[key] = r

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.45), layout="constrained",
                                   gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Panel superior: MSE medio en pasos 1, 5, 10 — Paper vs (0,001; 0,001) en PT y TF1
    style_ax(ax1, grid_axis="y")
    steps = np.array([0, 1, 2])
    paper = [0.67, 0.38, 0.35]
    pt_001 = [float(rows[("pytorch", "0.001", "0.001", p)]["media"]) for p in (1, 5, 10)]
    tf_001 = [float(rows[("tf1", "0.001", "0.001", p)]["media"]) for p in (1, 5, 10)]
    pt_med = [0.354, 0.186, 0.154]  # mediana sobre tareas tras promediar semillas (0,01)

    ax1.plot(steps, paper, "--", color=INK, marker="x", ms=8, lw=2.0, label="Paper (Tabla 2 · media)")
    ax1.plot(steps, pt_001, color=OLIVE, marker="o", ms=7, lw=2.6, label="PyTorch · α = 0,001 (media, 0 div.)")
    ax1.plot(steps, tf_001, color=AMBER, marker="s", ms=6, lw=2.2, label="TF1 · α = 0,001 (media, 0 div.)")
    ax1.plot(steps, pt_med, ":", color=TERRACOTTA, marker="^", ms=6, lw=2.0, label="PyTorch · α = 0,01 (mediana)")

    for i, (pv, mv) in enumerate(zip(paper, pt_001)):
        ax1.annotate(f"{pv:.2f}".replace(".", ","), (i, pv), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=9.5, color=INK)
    ax1.set(
        xticks=steps,
        xticklabels=["Paso 1", "Paso 5", "Paso 10"],
        ylabel="MSE (K = 5)",
        ylim=(0, 0.94),
        title="Error al entrenar y probar con α = 0,001 frente a Tabla 2",
    )
    ax1.title.set_fontsize(11.5)
    ax1.title.set_fontweight("bold")
    ax1.yaxis.set_major_formatter(FuncFormatter(comma_fmt_1d))
    ax1.legend(loc="upper right", frameon=False, fontsize=8.8)

    # Panel inferior: % de tareas que divergen (pasos 1-10) en matriz 2x2 (PT y TF1)
    style_ax(ax2, grid_axis="y")
    combos = [
        ("0.01", "0.01", "0,01 → 0,01\n(réplica)"),
        ("0.01", "0.001", "0,01 → 0,001\n(paso lento)"),
        ("0.001", "0.001", "0,001 → 0,001\n(control)"),
        ("0.001", "0.01", "0,001 → 0,01\n(desacoplado)"),
    ]
    x = np.arange(len(combos))
    w = 0.34
    pt_div = [100.0 * int(rows[("pytorch", tr, te, 10)]["tareas_divergen_1_10"]) / 1800.0 for tr, te, _ in combos]
    tf_div = [100.0 * int(rows[("tf1", tr, te, 10)]["tareas_divergen_1_10"]) / 1800.0 for tr, te, _ in combos]

    b1 = ax2.bar(x - w / 2, pt_div, w, color=TERRACOTTA, label="PyTorch (n = 1 800)")
    b2 = ax2.bar(x + w / 2, tf_div, w, color=AMBER, label="TF1 oficial (n = 1 800)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            txt = "0 %" if h == 0 else (f"{h:.1f} %" if h < 5 else f"{h:.0f} %").replace(".", ",")
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.2, txt,
                     ha="center", va="bottom", fontsize=8.8, color=INK)

    ax2.set(
        xticks=x,
        xticklabels=[c[2] for c in combos],
        ylabel="% tareas div.",
        ylim=(0, 108),
        title=r"Matriz 2×2 ($\alpha_{\mathrm{train}} \rightarrow \alpha_{\mathrm{test}}$): tareas divergentes",
    )
    ax2.title.set_fontsize(11.5)
    ax2.title.set_fontweight("bold")
    ax2.yaxis.set_major_formatter(FuncFormatter(comma_fmt))
    ax2.legend(loc="upper left", frameon=False, fontsize=8.8)

    save(fig, "sinusoides_e8")


def omniglot():
    """Slide 6: gráfico de las 6 configuraciones + ejemplos con soporte y consulta."""
    res = read_json(ROOT / "figures/04_omniglot/o1_resumen.json")["filas"]
    labels = {
        "O1-5w1s": "5 cl. · 1 ej. (conv)",
        "O1-5w5s": "5 cl. · 5 ej. (conv)",
        "O1-20w1s": "20 cl. · 1 ej. (conv)",
        "O1-20w5s": "20 cl. · 5 ej. (conv)",
        "O1-5w1s-fc": "5 cl. · 1 ej. (sin conv)",
        "O1-5w5s-fc": "5 cl. · 5 ej. (sin conv)",
    }
    order = ["O1-5w5s", "O1-5w1s", "O1-20w5s", "O1-5w5s-fc", "O1-20w1s", "O1-5w1s-fc"]
    by_spec = {r["spec"]: r for r in res}
    rows = [by_spec[s] for s in order]

    fig, ax = plot((6.2, 3.45), grid_axis="x")
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        p_val, n_val = r["paper"], r["nuestro"]
        hl = r["spec"] == "O1-20w1s"
        c_line = TERRACOTTA if hl else SPINE
        ax.plot([p_val, n_val], [i, i], color=c_line, lw=2.8 if hl else 1.8, zorder=2)
        ax.scatter(p_val, i, color=INK, marker="D", s=46, zorder=4,
                   label="Paper (Tabla 1)" if i == 0 else None)
        ax.scatter(n_val, i, color=TERRACOTTA if hl else OLIVE, marker="o", s=64, zorder=5,
                   label="Réplica PyTorch" if i == 0 else None)
        # Anotación compacta
        right = max(p_val, n_val)
        txt = f"{n_val:.1f} % vs {p_val:.1f} %".replace(".", ",")
        ax.text(right + 0.45, i, txt, va="center", ha="left",
                fontsize=9.5, fontweight="bold" if hl else "normal",
                color=TERRACOTTA if hl else INK)

    ax.set(
        yticks=y,
        yticklabels=[labels[r["spec"]] for r in rows],
        xlim=(88.0, 105.5),
        xticks=[90, 95, 100],
        xlabel="Precisión media en 600 tareas (%)",
    )
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(comma_fmt))
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=2, frameon=False, fontsize=9.8)
    save(fig, "omniglot_resumen")

    # Recorte limpio de los 6 primeros caracteres con soporte + consulta + predicciones (paso 0, 1, 5)
    with Image.open(ROOT / "figures/04_omniglot/fig_o1_ejemplos_20w1s_pytorch.png").convert("RGBA") as im:
        # Incluye etiqueta izquierda ('soporte'/'consulta') + letras A..F + filas 0,1,5
        crop = im.crop((18, 92, 620, 382))
        arr = np.array(crop)
        # Hacer transparente el fondo blanco puro para que funda con --paper
        white = (arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
        arr[white, 3] = 0
        Image.fromarray(arr).save(OUT / "omniglot_ejemplos.png")


def navegacion():
    """Slide 9 (curva retorno) y Slide 13 (meta externa), además de pósters de videos Nav2D."""
    e9 = read_json(ROOT / "figures/03_experimentos/E9/e9_resumen.json")
    fig, ax = plot((5.4, 3.05))
    for spec, label, color, marker in [
        ("E9-N2-100IT", "100 iteraciones (media 3 sem.)", OLIVE, "o"),
        ("N2-MAML", "500 iteraciones (media 3 sem.)", TERRACOTTA, "s"),
    ]:
        values = [r["media_por_paso"][:4] for r in e9["corridas"][spec]]
        ax.plot(range(4), np.mean(values, axis=0), marker=marker, ms=6.5, lw=2.6,
                color=color, label=label)
    ax.plot(range(4), e9["tabla4"]["MAML"], "--", lw=1.8, marker="x", ms=8,
            color=INK, label="Paper (Tabla 4)")
    ax.set(xticks=range(4), xlabel="Pasos de adaptación", ylabel="Retorno medio", ylim=(-44, 2))
    ax.yaxis.set_major_formatter(FuncFormatter(comma_fmt))
    ax.legend(loc="lower right", frameon=False, fontsize=9.3)
    save(fig, "retorno")

    # Meta externa (Slide 13 derecha) — mismo tamaño y leyenda arriba que extrapolacion.svg
    data = np.load(ROOT / "results/03_experimentos/E3/E9-N2-100IT/seed0/returns_ood.npz")
    fig, ax = plot((5.6, 3.55), grid_axis="both")
    ax.add_patch(Rectangle((-0.5, -0.5), 1.0, 1.0, color=PALE, alpha=0.85, zorder=0,
                           label="Región entrenada"))
    step = 3
    path = np.vstack(([0, 0], data["figure_path"][step, :data["figure_path_length"][step]]))
    ax.plot(*path.T, color=TERRACOTTA, lw=2.3, label="MAML, paso 3")
    ax.scatter(0, 0, color=INK, s=40, label="Inicio", zorder=5)
    ax.scatter(*data["goals"][0], marker="*", color=AMBER, edgecolor=INK, lw=0.7,
               s=180, label="Meta externa", zorder=6)
    ax.set_aspect("equal")
    ax.set(xlim=(-1.12, 0.72), ylim=(-0.65, 0.65),
           xticks=[-1.0, -0.5, 0.0, 0.5], yticks=[-0.5, 0.0, 0.5],
           xlabel="Posición x", ylabel="Posición y")
    ax.xaxis.set_major_formatter(FuncFormatter(comma_fmt_1d))
    ax.yaxis.set_major_formatter(FuncFormatter(comma_fmt_1d))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=2, frameon=False, fontsize=9.5)
    save(fig, "meta-externa")

    # Pósters estáticos para los videos de Nav2D
    for outname, gif_name in [
        ("nav2d_baselines_poster.png", "nav2d_maml_vs_baselines.gif"),
        ("nav2d_500_vs_100_poster.png", "nav2d_500it_vs_100it.gif"),
    ]:
        with Image.open(HERE / "videos" / gif_name) as im:
            n = getattr(im, "n_frames", 1)
            im.seek(n - 5)
            im.convert("RGB").save(OUT / outname)


def locomocion():
    """Slide 10 (póster y Ant) y Slide 11 (gráfico de dos controles en locomoción)."""
    with Image.open(HERE / "videos/ejemplos/loco_CD_maml_adelante_vs_atras.gif") as im:
        im.seek(95)
        im.convert("RGB").save(OUT / "locomocion.png")

    with Image.open(ROOT / "figures/06_locomocion/robot_ant.png") as im:
        im.convert("RGB").save(OUT / "robot_ant.png")

    # Leer tabla exacta de CD para Panel A
    l5 = {}
    with (ROOT / "figures/06_locomocion/l_vs_tabla5.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["paso"]) == 3:
                l5[(r["spec"], r["modelo"], r["recompensa"])] = float(r["nuestro"])
                paper_cd = float(r["paper"])

    # Datos de Ant (Slide 11 panel B) verificados en 07_discusion.tex línea 351 y l_vs_datos_publicados.csv
    ant_p1 = 541.95
    ant_05 = 527.24
    ant_001 = 546.78
    ant_pub = 499.11

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.7), layout="constrained")

    # Panel A: Half-Cheetah Dirección (paso 3) — cambiar la medida
    style_ax(ax1, grid_axis="y")
    vals_a = [
        l5[("L1-CD-MAML", "best", "L1")],  # 299.33
        l5[("L1-CD-MAML", "best", "L2")],  # 248.67
        286.62,                             # L2-CD-MAML best (it. 384, Tabla 5 informe)
        315.6532,                           # Paper Tabla 5 / datos publicados (315,7)
    ]
    labels_a = [
        "L1-CD\nescala texto",
        "L1-CD\nescala código",
        "L2-CD\nmejor ckpt",
        "Paper\nTabla 5",
    ]
    colors_a = [TERRACOTTA, AMBER, OLIVE, INK]
    bars = ax1.bar(range(4), vals_a, width=0.58, color=colors_a)
    for b, v in zip(bars, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
    # Llave visual destacando las mismas trayectorias
    ax1.annotate("", xy=(0, 348), xytext=(1, 348),
                 arrowprops=dict(arrowstyle="<->", color=TERRACOTTA, lw=1.6))
    ax1.text(0.62, 358, "Mismas trayectorias (−50,7)", ha="center", va="bottom",
             fontsize=9.3, color=TERRACOTTA, fontweight="bold")
    ax1.set(
        xticks=range(4),
        xticklabels=labels_a,
        ylabel="Retorno medio (paso 3)",
        ylim=(0, 405),
        title="Half-Cheetah · Dirección: cambia la escala",
    )
    ax1.title.set_fontsize(12)
    ax1.title.set_fontweight("bold")
    ax1.yaxis.set_major_formatter(FuncFormatter(comma_fmt))

    # Panel B: Ant Dirección (L2-AD-MAML) — cambiar la conducta
    style_ax(ax2, grid_axis="y")
    ax2.axhline(ant_pub, ls="--", color=MUTED, lw=1.4, label="Datos publicados paso 3 (499,1)")
    ax2.plot([1, 3], [ant_p1, ant_001], color=OLIVE, marker="o", ms=8, lw=3.0,
             label="0,01·α₁ (código oficial)")
    ax2.plot([1, 3], [ant_p1, ant_05], color=TERRACOTTA, marker="s", ms=8, lw=3.0,
             label="0,5·α₁ (texto del paper)")
    ax2.annotate("541,9", (1, ant_p1), textcoords="offset points", xytext=(-6, 10),
                 ha="center", fontsize=10.5, fontweight="bold", color=INK)
    ax2.annotate("546,8", (3, ant_001), textcoords="offset points", xytext=(0, 10),
                 ha="center", fontsize=10.5, fontweight="bold", color=OLIVE)
    ax2.annotate("527,2\n(−14,7)", (3, ant_05), textcoords="offset points", xytext=(0, -26),
                 ha="center", fontsize=10, fontweight="bold", color=TERRACOTTA)
    ax2.set(
        xticks=[1, 3],
        xticklabels=["Paso 1\n(mismo modelo)", "Paso 3\n(pasos distintos)"],
        xlim=(0.6, 3.55),
        ylim=(485, 568),
        ylabel="Retorno medio",
        title="Ant · Dirección: cambia el paso de prueba",
    )
    ax2.title.set_fontsize(12)
    ax2.title.set_fontweight("bold")
    ax2.yaxis.set_major_formatter(FuncFormatter(comma_fmt))
    ax2.legend(loc="lower left", frameon=False, fontsize=9.3)

    save(fig, "loco_controles")


def fomaml():
    """Slide 12: desempeño MAML vs FOMAML (sinusoides y Nav2D) y ahorro de costo (E1/E8)."""
    # 1) Sinusoides K=5, alpha=0,001 (E8, PyTorch oficial, n=1800)
    e8 = {}
    with (ROOT / "figures/03_experimentos/E8/tab_e8_2x2.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["tipo"] == "metricas" and r["codigo"] == "pytorch" and r["protocolo"] == "oficial"
                    and r["alpha_train"] == "0.001" and r["alpha_test"] == "0.001"
                    and r["k"] == "5" and r["corrida"] == "todas"):
                e8[(r["metodo"], int(r["paso"]))] = float(r["media"])

    maml_sin = [e8[("MAML", p)] for p in (1, 5, 10)]
    fo_sin = [e8[("FOMAML", p)] for p in (1, 5, 10)]

    # 2) Navegación 2D 100 it., 3 semillas (E1)
    def parse_val(s):
        return float(s.split("±")[0].strip())

    nav_rows = {"E9-N2-100IT": [], "E1-N2-FOMAML-100IT": []}
    with (ROOT / "figures/03_experimentos/E1/tab_e1_nav2d.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["spec"] in nav_rows:
                nav_rows[r["spec"]].append([parse_val(r[f"paso {p}"]) for p in range(4)])

    maml_nav = np.mean(nav_rows["E9-N2-100IT"], axis=0)
    fo_nav = np.mean(nav_rows["E1-N2-FOMAML-100IT"], axis=0)

    # Figura izquierda: desempeño en dos dominios
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 4.15), layout="constrained")

    style_ax(ax1, grid_axis="y")
    xs = np.array([0, 1, 2])
    l1, = ax1.plot(xs, maml_sin, color=TERRACOTTA, marker="o", ms=7.5, lw=2.8, label="MAML (2.º orden)")
    l2, = ax1.plot(xs, fo_sin, color=OLIVE, marker="s", ms=7.0, lw=2.8, label="FOMAML (1.er orden)")
    ax1.annotate(f"{maml_sin[0]:.2f}".replace(".", ","), (0, maml_sin[0]),
                 textcoords="offset points", xytext=(-10, -17), ha="center",
                 fontsize=9.8, fontweight="bold", color=TERRACOTTA)
    ax1.annotate(f"{maml_sin[-1]:.2f}".replace(".", ","), (2, maml_sin[-1]),
                 textcoords="offset points", xytext=(0, -16), ha="center",
                 fontsize=9.8, fontweight="bold", color=TERRACOTTA)
    ax1.annotate(f"{fo_sin[0]:.2f}".replace(".", ","), (0, fo_sin[0]),
                 textcoords="offset points", xytext=(0, 9), ha="center",
                 fontsize=9.8, fontweight="bold", color=OLIVE)
    ax1.annotate(f"{fo_sin[-1]:.2f}".replace(".", ","), (2, fo_sin[-1]),
                 textcoords="offset points", xytext=(0, 9), ha="center",
                 fontsize=9.8, fontweight="bold", color=OLIVE)
    ax1.set(
        xticks=xs,
        xticklabels=["Paso 1", "Paso 5", "Paso 10"],
        xlim=(-0.3, 2.35),
        ylim=(0, 1.05),
        ylabel="MSE medio (↓ mejor)",
        title="Sinusoides (K = 5, α = 0,001)",
    )
    ax1.title.set_fontsize(11.5)
    ax1.title.set_fontweight("bold")
    ax1.yaxis.set_major_formatter(FuncFormatter(comma_fmt_1d))

    style_ax(ax2, grid_axis="y")
    xn = np.arange(4)
    ax2.plot(xn, maml_nav, color=TERRACOTTA, marker="o", ms=7.5, lw=2.8)
    ax2.plot(xn, fo_nav, color=OLIVE, marker="s", ms=6.8, lw=2.6, ls="--")
    ax2.annotate(f"{maml_nav[-1]:.2f}".replace(".", ",").replace("-", "−"), (3, maml_nav[-1]),
                 textcoords="offset points", xytext=(-6, -17), ha="center",
                 fontsize=9.8, fontweight="bold", color=TERRACOTTA)
    ax2.annotate(f"{fo_nav[-1]:.2f}".replace(".", ",").replace("-", "−"), (3, fo_nav[-1]),
                 textcoords="offset points", xytext=(-6, 9), ha="center",
                 fontsize=9.8, fontweight="bold", color=OLIVE)
    ax2.set(
        xticks=xn,
        xticklabels=["0", "1", "2", "3"],
        xlim=(-0.25, 3.35),
        ylim=(-45, 3),
        xlabel="Pasos de adaptación",
        ylabel="Retorno medio (↑ mejor)",
        title="Navegación 2D (100 it., 3 sem.)",
    )
    ax2.title.set_fontsize(11.5)
    ax2.title.set_fontweight("bold")
    ax2.yaxis.set_major_formatter(FuncFormatter(comma_fmt))

    fig.legend(handles=[l1, l2], loc="outside upper center", ncol=2, frameon=False, fontsize=11)
    save(fig, "fomaml_desempeno")

    # 3) Figura derecha: costo relativo de FOMAML frente a MAML = 100 %
    costo = {}
    with (ROOT / "figures/03_experimentos/E1/tab_e1_costo.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            costo[(r["medición"], r["spec"], r["pasos internos"])] = (
                float(r["ms/it"].split("±")[0].strip()),
                float(r["memoria pico MiB"].split()[0]) if r["memoria pico MiB"] else None,
            )

    t_sin_m = costo[("corrida completa", "S1-MAML", "1")][0]
    t_sin_f = costo[("corrida completa", "S1-FOMAML", "1")][0]
    t_nav_m = costo[("corrida completa", "E9-N2-100IT", "1")][0]
    t_nav_f = costo[("corrida completa", "E1-N2-FOMAML-100IT", "1")][0]
    mem_m = costo[("benchmark aislado", "N1-MAML", "1")][1]
    mem_f = costo[("benchmark aislado", "N1-FOMAML", "1")][1]

    ratios = [
        ("Tiempo · Sinusoides\n(4,52 vs 6,06 ms)", 100.0 * t_sin_f / t_sin_m),
        ("Tiempo · Nav. 2D\n(312 vs 408 ms)", 100.0 * t_nav_f / t_nav_m),
        ("Memoria GPU · Nav. 2D\n(89 vs 152 MiB)", 100.0 * mem_f / mem_m),
    ]

    fig, ax = plot((4.35, 2.55), grid_axis="x")
    y = np.arange(len(ratios))
    vals = [r[1] for r in ratios]
    ax.axvline(100, ls="--", color=TERRACOTTA, lw=1.6, zorder=1)
    ax.text(100, -0.58, "MAML (100 %)", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color=TERRACOTTA)
    ax.barh(y, vals, height=0.52, color=OLIVE, zorder=2)
    for i, v in enumerate(vals):
        ahorro = round(100 - v)
        ax.text(v - 3.5, i, f"−{ahorro} %", va="center", ha="right",
                fontsize=10.5, fontweight="bold", color="white", zorder=3)
    ax.set(
        yticks=y,
        yticklabels=[r[0] for r in ratios],
        xlim=(0, 114),
        ylim=(2.55, -0.82),
        xticks=[0, 50, 100],
        xticklabels=["0 %", "50 %", "100 %"],
        xlabel="Costo de FOMAML (% de MAML)",
    )
    ax.tick_params(axis="y", labelsize=9.3)
    ax.tick_params(axis="x", labelsize=9.5)
    save(fig, "fomaml_costo")


def extrapolacion():
    """Slide 13 izquierda: perfil de error mediano en [-10, 10] sobre 1 000 tareas (E2c)."""
    def load_profile(method, key):
        arrs = []
        for s in (0, 1, 2):
            with np.load(ROOT / f"results/03_experimentos/E2/pytorch/{method}/seed{s}/errores.npz") as d:
                grid = d["E2c_grid"]
                arrs.append(d[key])
        return grid, np.mean(arrs, axis=0)

    grid, maml_p = load_profile("S1-MAML", "E2c_k5_perfil_paso10")
    _, pre_p = load_profile("S1-PRE", "E2c_k5_perfil_paso10")
    _, ora_p = load_profile("S1-ORACLE", "E2c_k5_perfil_paso0")

    fig, ax = plot((5.6, 3.55), grid_axis="y")
    ax.axvspan(-5, 5, color=PALE, alpha=0.85, zorder=0, label="Región entrenada")
    ax.plot(grid, maml_p, color=TERRACOTTA, lw=2.6, label="MAML, paso 10")
    ax.plot(grid, pre_p, color=AMBER, lw=2.0, label="Preentrenado")
    ax.plot(grid, ora_p, "--", color=INK, lw=1.7, label="Oráculo")
    ax.set_yscale("log")
    ax.set(
        xlim=(-10, 10),
        ylim=(3e-4, 2e2),
        xticks=[-10, -5, 0, 5, 10],
        xlabel="Entrada x",
        ylabel="MSE mediano (escala log)",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(comma_fmt))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=2, frameon=False, fontsize=9.5)
    save(fig, "extrapolacion")


def tipografias():
    # Las tipografías de la presentación (Inter y Source Serif 4) están versionadas en recursos/.
    faltan = [f for f in ("Inter.woff2", "Source-Serif-4.woff2") if not (OUT / f).exists()]
    if faltan:
        raise FileNotFoundError(f"Faltan tipografías en {OUT}: {', '.join(faltan)}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11.5,
        "axes.labelcolor": INK,
        "text.color": INK,
        "svg.hashsalt": "maml-exposicion-warm",
    })
    sinusoides()
    maml_esquema()
    sinusoides_e8()
    omniglot()
    navegacion()
    locomocion()
    fomaml()
    extrapolacion()
    tipografias()
    print("Figuras y pósters generados correctamente en", OUT)
