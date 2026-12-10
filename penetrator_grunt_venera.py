"""
=====================================================================
 МОДЕЛИРОВАНИЕ ВНЕДРЕНИЯ ЗОНДА-ПЕНЕТРАТОРА В ГРУНТ ВЕНЕРЫ
 Модель Понселе | шаг Qk = 0.5°, шаг V0 = 1 м/с
 Геометрия: усечённый носовой конус с плоским торцом и отверстием
 грунтозаборника + цилиндр + тормозная юбка (тот же угол Qk)
 Отделяемая передняя часть: после входа юбки в грунт передняя часть
 уходит вниз сама, задняя (с юбкой) тормозится отдельно.
 Параллелизм: pool.starmap — без Pipe, без ограничений на macOS
=====================================================================
"""

import math as m
import time
import bisect
import multiprocessing
import numpy as np
import matplotlib
#matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────
#  ПАРАМЕТРЫ ПЕНЕТРАТОРА
# ─────────────────────────────────────────────────────────────────
MASS    = 120.0          # полная масса зонда, кг
M_FORE  = 60.0           # масса отделяемой передней части, кг  (ДОПУЩЕНИЕ: пропорц. длине)
M_AFT   = MASS - M_FORE  # масса задней части с юбкой, кг

L_TOT   = 1.60           # полная длина корпуса, м
L_FORE  = 0.70           # длина отделяемой передней части (вместе с носовым конусом), м
D_BODY  = 0.2            # диаметр трубы корпуса, м
D_TIP   = 0.06           # диаметр плоского торца усечённого носа, м   (ДОПУЩЕНИЕ)
D_HOLE  = 0.03           # диаметр отверстия грунтозаборника в торце, м (ДОПУЩЕНИЕ)
HOLE_OPEN = True         # True — грунт входит в отверстие без сопротивления,
                         # False — отверстие забито пробкой (торец сплошной)
D_SKIRT = 0.3            # макс. наружный диаметр тормозной юбки, м  (ДОПУЩЕНИЕ: ≈2.5 D_BODY, по фото)

QK_DESIGN = 25.0         # проектный угол раствора (полуугол 12.5°) — отмечается на графиках

R_BODY  = D_BODY / 2.0
R_TIP   = D_TIP / 2.0
R_HOLE  = D_HOLE / 2.0
R_SKIRT = D_SKIRT / 2.0
S_M     = m.pi * R_BODY ** 2

G_VENUS = 8.87
G0      = 9.81   # стандартное g для нормировки перегрузки, м/с²

# ─────────────────────────────────────────────────────────────────
#  СВОЙСТВА БАЗОВЫХ ГРУНТОВ
# ─────────────────────────────────────────────────────────────────
SEDIMENT = {'sigma_c': 3e6,  'rho_s': 1500.0, 'label': 'Осадок'}
BASALT   = {'sigma_c': 80e6, 'rho_s': 2800.0, 'label': 'Базальт'}

# ─────────────────────────────────────────────────────────────────
#  ОДНОРОДНЫЕ ГРУНТЫ
# ─────────────────────────────────────────────────────────────────
PURE_SOILS = {
    'Осадочный грунт (Венера-13,  σ_c = 3 МПа)': SEDIMENT,
    'Базальт (Венера-14,  σ_c = 80 МПа)':         BASALT,
}

# ─────────────────────────────────────────────────────────────────
#  СЛОИСТЫЕ ГРУНТЫ  (layers циклически повторяются)
# ─────────────────────────────────────────────────────────────────
MIXED_SOILS = {
    'Слоистый: осадок 0.5 м / базальт 0.5 м': {
        'layers': [(SEDIMENT, 0.5), (BASALT, 0.5)]
    },
    'Слоистый: осадок 1 м / базальт 0.5 м': {
        'layers': [(SEDIMENT, 1.0), (BASALT, 0.5)]
    },
    'Слоистый: осадок 2 м / базальт 1 м': {
        'layers': [(SEDIMENT, 2.0), (BASALT, 1.0)]
    },
    'Слоистый: осадок 0.5 м / базальт 2 м': {
        'layers': [(SEDIMENT, 0.5), (BASALT, 2.0)]
    },
}

# ─────────────────────────────────────────────────────────────────
#  СЕТКА ПАРАМЕТРОВ
# ─────────────────────────────────────────────────────────────────
QK_STEP = 0.5
V0_STEP = 1

QK_VALUES = [round(10.0 + i * QK_STEP, 2)
             for i in range(int((90 - 10) / QK_STEP) + 1)]   # 161 значение
V0_VALUES = list(range(50, 136, V0_STEP))                     # 86 значений

X_REQUIRED = 3.0     # требуемая глубина внедрения передней части, м
X_MAX_SIM  = 30.0    # ограничение симуляции
DT         = 1e-4    # шаг РК4, с

# траектории сохраняются только для этих случаев (экономия памяти)
TRAJ_CASES = [(135, 25.0), (100, 25.0), (75, 25.0), (50, 25.0), (135, 60.0)]

cToRad = m.pi / 180.0


# ─────────────────────────────────────────────────────────────────
#  ФУНКЦИЯ РК4 — без изменений из исходного кода проекта
# ─────────────────────────────────────────────────────────────────
def runge_kutta_4(equations, initial, dt, dx):
    k1 = {key: 0 for key in dx}
    k2 = {key: 0 for key in dx}
    k3 = {key: 0 for key in dx}
    k4 = {key: 0 for key in dx}

    for eq in equations:
        derivative, key = eq(initial)
        if key in dx:
            k1[key] = derivative

    state_k2 = initial.copy()
    for key in dx:
        state_k2[key] += dt / 2 * k1[key]
    for eq in equations:
        derivative, key = eq(state_k2)
        if key in dx:
            k2[key] = derivative

    state_k3 = initial.copy()
    for key in dx:
        state_k3[key] += dt / 2 * k2[key]
    for eq in equations:
        derivative, key = eq(state_k3)
        if key in dx:
            k3[key] = derivative

    state_k4 = initial.copy()
    for key in dx:
        state_k4[key] += dt * k3[key]
    for eq in equations:
        derivative, key = eq(state_k4)
        if key in dx:
            k4[key] = derivative

    new_values = []
    for key in dx:
        new_val = initial[key] + (dt / 6) * (
            k1[key] + 2 * k2[key] + 2 * k3[key] + k4[key]
        )
        new_values.append(new_val)
    return new_values


DX_KEYS_GRUNT = ['V', 'x']


# ─────────────────────────────────────────────────────────────────
#  КОЭФФИЦИЕНТЫ ПОНСЕЛЕ  (без изменений)
# ─────────────────────────────────────────────────────────────────
def poncelet_coeffs(Qk_deg, sigma_c, rho_s):
    alpha = (Qk_deg / 2.0) * cToRad
    sin2  = m.sin(alpha) ** 2
    cos2  = m.cos(alpha) ** 2
    A     = sigma_c * sin2
    B     = rho_s * sin2 * (1.0 + cos2) / 2.0
    return A, B


# ─────────────────────────────────────────────────────────────────
#  ГЕОМЕТРИЯ ЗОНДА
#  Координата z отсчитывается от переднего торца назад вдоль оси.
#  Передняя часть: плоский торец (кольцо вокруг отверстия грунтозаборника)
#                  + усечённый конус до диаметра трубы.
#  Задняя часть:   труба + тормозная юбка того же угла в хвосте.
#  Если при остром угле конус не помещается в свою часть корпуса,
#  он усекается сильнее (торец шире, юбка меньше по диаметру).
#  Участок = (z0, r_in, r_out, tg_alpha, Qk_участка); tg_alpha = inf — плоский торец.
# ─────────────────────────────────────────────────────────────────
def geometry(Qk_deg):
    t = m.tan((Qk_deg / 2.0) * cToRad)
    L_nose = min((R_BODY - R_TIP) / t, L_FORE)
    r_tip  = R_BODY - L_nose * t
    r_hole = R_HOLE if HOLE_OPEN else 0.0
    L_aft  = L_TOT - L_FORE
    L_sk   = min((R_SKIRT - R_BODY) / t, L_aft)
    r_sk   = R_BODY + L_sk * t
    fore = []
    if r_tip > r_hole:
        fore.append((0.0, r_hole, r_tip, m.inf, 180.0))       # плоский торец
    fore.append((0.0, r_tip, R_BODY, t, Qk_deg))               # усечённый конус
    aft = [(L_TOT - L_sk, R_BODY, r_sk, t, Qk_deg)]            # юбка
    return {'fore': fore, 'aft': aft, 'L_nose': L_nose, 'r_tip': r_tip,
            'L_skirt': L_sk, 'r_skirt': r_sk}


# ─────────────────────────────────────────────────────────────────
#  СИЛА СОПРОТИВЛЕНИЯ
#  x — глубина переднего торца (для задней части — «виртуальный» торец).
#  Учитывается только погружённая часть участка; каждое кольцо
#  тормозится грунтом того слоя, в котором оно находится.
#  Труба сопротивления не даёт (трение не учитывается),
#  задняя часть после отделения идёт по каналу диаметра D_BODY.
# ─────────────────────────────────────────────────────────────────
def make_soil(layers_spec):
    """layers_spec: tuple of (sigma_c, rho_s, thick). Для однородного thick = inf.
    Возвращает функцию «номер слоя по глубине» и список границ слоёв."""
    thicks = [t for _, _, t in layers_spec]
    total  = sum(thicks)
    n      = len(thicks)
    bounds = []
    if m.isfinite(total):
        acc = 0.0
        while acc < X_MAX_SIM + L_TOT + total:
            for t in thicks:
                acc += t
                bounds.append(acc)

    def layer_at(d):
        if n == 1:
            return 0
        d_mod = d % total
        acc = 0.0
        for k, t in enumerate(thicks):
            acc += t
            if d_mod < acc:
                return k
        return n - 1

    return layer_at, bounds


def prep_segments(segs, layers_spec):
    """Добавляет к каждому участку коэффициенты Понселе для каждого слоя."""
    return [(z0, r_in, r_out, t,
             [poncelet_coeffs(q, s, r) for s, r, _ in layers_spec])
            for z0, r_in, r_out, t, q in segs]


def seg_force(x, V, seg, layer_at, bounds):
    z0, r_in, r_out, t, coeffs = seg
    if x <= z0:
        return 0.0
    if t == m.inf:                                # плоский торец
        A, B = coeffs[layer_at(x - z0)]
        return m.pi * (r_out * r_out - r_in * r_in) * (A + B * V * V)
    z_end = min(z0 + (r_out - r_in) / t, x)      # погружено до z = x (поверхность)
    d_lo = x - z_end                              # верх погружённой части
    d_hi = x - z0                                 # низ (передний край участка)
    i0 = bisect.bisect_right(bounds, d_lo)
    i1 = bisect.bisect_left(bounds, d_hi)
    cuts = [d_lo] + bounds[i0:i1] + [d_hi]
    V2 = V * V
    F  = 0.0
    for da, db in zip(cuts[:-1], cuts[1:]):
        A, B = coeffs[layer_at(0.5 * (da + db))]
        r_a = r_in + (x - db - z0) * t            # глубже → ближе к переднему краю
        r_b = r_in + (x - da - z0) * t
        F  += m.pi * (r_b * r_b - r_a * r_a) * (A + B * V2)
    return F


# ─────────────────────────────────────────────────────────────────
#  ВОРКЕР
#  Фаза 1 (joined): зонд целиком, сила = нос + юбка, масса MASS.
#  Отделение: когда задняя часть сама по себе тормозилась бы сильнее
#  передней (F_skirt/M_AFT > F_nose/M_FORE) — связь не держит растяжение.
#  Фаза 2: две независимые части. Если задняя догоняет переднюю —
#  неупругое соединение (сохранение импульса) и снова фаза 1.
#  Возвращает (V0, Qk, x_fore, x_aft_front, max_g_fore, max_g_aft, x_sep, hist)
# ─────────────────────────────────────────────────────────────────
def worker(V0, Qk_deg, layers_spec, want_hist):
    nan = float('nan')
    geo  = geometry(Qk_deg)
    fore = prep_segments(geo['fore'], layers_spec)
    aft  = prep_segments(geo['aft'],  layers_spec)
    layer_at, bounds = make_soil(layers_spec)

    def F_n(x, V):
        return sum(seg_force(x, V, s, layer_at, bounds) for s in fore)

    def F_s(x, V):
        return sum(seg_force(x, V, s, layer_at, bounds) for s in aft)

    def dx_eq(s):
        return s['V'], 'x'

    def dV_joined(s):
        return G_VENUS - (F_n(s['x'], s['V']) + F_s(s['x'], s['V'])) / MASS, 'V'

    def dV_fore(s):
        return G_VENUS - F_n(s['x'], s['V']) / M_FORE, 'V'

    def dV_aft(s):
        return G_VENUS - F_s(s['x'], s['V']) / M_AFT, 'V'

    EQ_J = [dV_joined, dx_eq]
    EQ_F = [dV_fore,   dx_eq]
    EQ_A = [dV_aft,    dx_eq]

    Vf = Va = float(V0)
    xf = xa = 0.0          # xa — «виртуальная вершина» задней части (та же система z)
    joined = True
    x_sep  = nan
    max_gf = 0.0
    max_ga = 0.0
    hist   = {'xf': [0.0], 'Vf': [Vf], 'xa': [-L_FORE], 'Va': [Va]} if want_hist else None
    step   = 0

    while True:
        if joined:
            Fn = F_n(xf, Vf)
            Fs = F_s(xf, Vf)
            if Fs / M_AFT > Fn / M_FORE:                    # отделение
                joined = False
                if m.isnan(x_sep):
                    x_sep = xf
            else:
                g = (Fn + Fs) / (MASS * G0)
                max_gf = max(max_gf, g)
                max_ga = max(max_ga, g)
                V_new, x_new = runge_kutta_4(EQ_J, {'V': Vf, 'x': xf}, DT, DX_KEYS_GRUNT)
                if V_new <= 0.0:
                    break
                Vf = Va = V_new
                xf = xa = x_new

        if not joined:
            if Vf > 0.0:
                max_gf = max(max_gf, F_n(xf, Vf) / (M_FORE * G0))
                V_new, x_new = runge_kutta_4(EQ_F, {'V': Vf, 'x': xf}, DT, DX_KEYS_GRUNT)
                if V_new <= 0.0:
                    Vf = 0.0
                else:
                    Vf, xf = V_new, x_new
            if Va > 0.0:
                max_ga = max(max_ga, F_s(xa, Va) / (M_AFT * G0))
                V_new, x_new = runge_kutta_4(EQ_A, {'V': Va, 'x': xa}, DT, DX_KEYS_GRUNT)
                if V_new <= 0.0:
                    Va = 0.0
                else:
                    Va, xa = V_new, x_new
            if xa >= xf and Va >= Vf:                       # задняя догнала переднюю
                V = (M_FORE * Vf + M_AFT * Va) / MASS
                Vf = Va = V
                xa = xf
                joined = True
                if V <= 0.0:
                    break
            elif Vf <= 0.0 and Va <= 0.0:
                break

        if xf >= X_MAX_SIM:
            break
        step += 1
        if want_hist and step % 10 == 0:
            hist['xf'].append(xf); hist['Vf'].append(Vf)
            hist['xa'].append(xa - L_FORE); hist['Va'].append(Va)

    return V0, Qk_deg, xf, xa - L_FORE, max_gf, max_ga, x_sep, hist


# ─────────────────────────────────────────────────────────────────
#  ЗАПУСК РАСЧЁТА + СБОРКА СЕТКИ
# ─────────────────────────────────────────────────────────────────
def build_grid(raw_results):
    n_V0 = len(V0_VALUES)
    n_Qk = len(QK_VALUES)
    shape = (n_V0, n_Qk)
    res = {k: np.full(shape, np.nan) for k in ('x_fore', 'x_aft', 'g_fore', 'g_aft', 'x_sep')}
    trajectories = {}
    qk_index = {q: j for j, q in enumerate(QK_VALUES)}
    v0_index = {v: i for i, v in enumerate(V0_VALUES)}

    for V0_r, Qk_r, xf, xa, gf, ga, xs, hist in raw_results:
        i = v0_index[int(round(V0_r))]
        j = qk_index[Qk_r]
        res['x_fore'][i, j] = xf
        res['x_aft'][i, j]  = xa
        res['g_fore'][i, j] = gf
        res['g_aft'][i, j]  = ga
        res['x_sep'][i, j]  = xs
        if hist is not None:
            trajectories[(int(V0_r), round(Qk_r, 1))] = hist
    return res, trajectories


def run_grid(layers, n_cpu):
    """layers: list of (soil_dict, thickness); для однородного — [(soil, inf)]."""
    spec = tuple((s['sigma_c'], s['rho_s'], t) for s, t in layers)
    traj_set = set(TRAJ_CASES)
    args = [(V0, Qk, spec, (V0, Qk) in traj_set)
            for V0 in V0_VALUES for Qk in QK_VALUES]
    t0 = time.time()
    with multiprocessing.Pool(processes=n_cpu) as pool:
        raw = pool.starmap(worker, args, chunksize=64)
    print(f'  Расчёт завершён за {time.time() - t0:.1f} с')
    return build_grid(raw)


# ─────────────────────────────────────────────────────────────────
#  ГРАФИКИ
# ─────────────────────────────────────────────────────────────────
FONT = 'Times New Roman'
FS   = 14
plt.rcParams['font.family']    = FONT
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = FS


def _cmap(name):
    cm = plt.get_cmap(name).copy()
    cm.set_bad('lightgrey')          # серым — геометрически невозможные углы
    return cm


def _vmin_curve(grid):
    out = []
    for j in range(len(QK_VALUES)):
        val = float('nan')
        for i in range(len(V0_VALUES)):
            if grid[i, j] >= X_REQUIRED:
                val = float(V0_VALUES[i])
                break
        out.append(val)
    return np.array(out)


def _design_mark(ax, color='white'):
    """Вертикальная линия проектного угла Qk."""
    ax.axvline(x=QK_DESIGN, color=color, linestyle='-.', linewidth=1.5,
               label=f'Проект: Qk = {QK_DESIGN:g}°')


def plot_soil(soil_name, res, trajectories, layers=None):
    V0a = np.array(V0_VALUES, dtype=float)
    Qka = np.array(QK_VALUES,  dtype=float)
    tag = soil_name[:28]
    rg  = res['x_fore']
    rgm = np.ma.masked_invalid(rg)
    rmax = np.nanmax(rg) if np.any(~np.isnan(rg)) else 0.0

    # ── 1. Тепловая карта глубины передней части ─────────────────
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 1 — Тепловая карта')
    vmax = min(rmax, X_MAX_SIM)
    pcm  = ax.pcolormesh(Qka, V0a, rgm, cmap=_cmap('jet'),
                         shading='auto', vmin=0, vmax=vmax)
    fig.colorbar(pcm, ax=ax, label='Глубина передней части, м')
    if rmax >= X_REQUIRED:
        cs = ax.contour(Qka, V0a, rgm, levels=[X_REQUIRED], colors='white', linewidths=2.5)
        ax.clabel(cs, fmt=f'x = {X_REQUIRED} м', fontsize=11, colors='white')
    ax.set_xlabel('Угол раствора конуса, °')
    ax.set_ylabel('Скорость внедрения, м/с')
    ax.set_title(f'Глубина внедрения передней (отделяемой) части\n{soil_name}')
    ax.grid(alpha=0.2, color='white')
    _design_mark(ax)
    plt.tight_layout()

    # ── 2. Карта надёжности ───────────────────────────────────────
    reliability = np.where(np.isnan(rg), np.nan, (rg >= X_REQUIRED).astype(float))
    relm = np.ma.masked_invalid(reliability)
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 2 — Надёжность')
    pcm2 = ax.pcolormesh(Qka, V0a, relm, cmap=_cmap('RdYlGn'),
                         shading='auto', vmin=0, vmax=1)
    cb2  = fig.colorbar(pcm2, ax=ax, ticks=[0.0, 0.5, 1.0])
    cb2.ax.set_yticklabels(['Недостаточно', '', 'Выполнено'], fontsize=11)
    if relm.count() and 0 < relm.max() and relm.min() < 1:
        ax.contour(Qka, V0a, relm, levels=[0.5], colors='black',
                   linewidths=2.5, linestyles='--')
    ax.set_xlabel('Угол раствора конуса, °')
    ax.set_ylabel('Скорость внедрения, м/с')
    ax.set_title(f'Критерий надёжности (x ≥ {X_REQUIRED} м)\n{soil_name}')
    ax.grid(alpha=0.3)
    _design_mark(ax)
    plt.tight_layout()

    # ── 3. Максимальная перегрузка передней части ────────────────
    for key, ttl, num in (('g_fore', 'передней части (приборы)', '3'),
                          ('g_aft',  'задней части (юбка)',      '3б')):
        g = res[key]
        fig, ax = plt.subplots(figsize=(11, 6))
        fig.canvas.manager.set_window_title(f'[{tag}] {num} — Макс. перегрузка {ttl}')
        pcm3 = ax.pcolormesh(Qka, V0a, np.ma.masked_invalid(g),
                             cmap=_cmap('hot_r'), shading='auto')
        fig.colorbar(pcm3, ax=ax, label='Максимальная перегрузка, g')
        ax.set_xlabel('Угол раствора конуса, °')
        ax.set_ylabel('Скорость внедрения, м/с')
        ax.set_title(f'Макс. перегрузка {ttl} (пик: {np.nanmax(g):.0f} g)\n{soil_name}')
        ax.grid(alpha=0.2, color='white')
        _design_mark(ax)
        plt.tight_layout()

    # ── 3в. Глубина остановки задней части ───────────────────────
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 3в — Задняя часть')
    pcm4 = ax.pcolormesh(Qka, V0a, np.ma.masked_invalid(res['x_aft']),
                         cmap=_cmap('viridis'), shading='auto')
    fig.colorbar(pcm4, ax=ax, label='Глубина переднего торца задней части, м')
    ax.set_xlabel('Угол раствора конуса, °')
    ax.set_ylabel('Скорость внедрения, м/с')
    ax.set_title(f'Где остановилась задняя часть с юбкой\n{soil_name}')
    ax.grid(alpha=0.2, color='white')
    _design_mark(ax)
    plt.tight_layout()

    # ── 4. Глубина(V0) при фиксированных углах ───────────────────
    sel_qk  = [10, 20, QK_DESIGN, 30, 45, 60, 90]
    colors7 = plt.cm.tab10(np.linspace(0, 0.6, len(sel_qk)))
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 4 — Глубина vs V0')
    for col, Qk in zip(colors7, sel_qk):
        j = min(range(len(QK_VALUES)), key=lambda k: abs(QK_VALUES[k] - Qk))
        ax.plot(V0a, rg[:, j], label=f'Qk = {QK_VALUES[j]}°', color=col, linewidth=2)
    ax.axhline(y=X_REQUIRED, color='red', linestyle='--',
               linewidth=1.8, label=f'x_треб = {X_REQUIRED} м')
    ax.set_xlabel('Скорость внедрения, м/с')
    ax.set_ylabel('Глубина передней части, м')
    ax.set_title(f'Зависимость глубины от скорости\n{soil_name}')
    ax.legend(fontsize=11)
    ax.grid(True)
    plt.tight_layout()

    # ── 5. Глубина(Qk) при фиксированных скоростях ───────────────
    sel_v0  = [50, 65, 80, 100, 120, 135]
    colors6 = plt.cm.tab10(np.linspace(0, 0.5, len(sel_v0)))
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 5 — Глубина vs Qk')
    for col, V0 in zip(colors6, sel_v0):
        i = min(range(len(V0_VALUES)), key=lambda k: abs(V0_VALUES[k] - V0))
        ax.plot(Qka, rg[i, :], label=f'V0 = {V0_VALUES[i]} м/с', color=col, linewidth=2)
    ax.axhline(y=X_REQUIRED, color='red', linestyle='--',
               linewidth=1.8, label=f'x_треб = {X_REQUIRED} м')
    _design_mark(ax, color='black')
    ax.set_xlabel('Угол раствора конуса, °')
    ax.set_ylabel('Глубина передней части, м')
    ax.set_title(f'Зависимость глубины от угла конуса\n{soil_name}')
    ax.legend(fontsize=11)
    ax.grid(True)
    plt.tight_layout()

    # ── 6. Траектории V(x) в грунте ──────────────────────────────
    colors5 = plt.cm.tab10(np.linspace(0, 0.45, len(TRAJ_CASES)))
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 6 — V(x) в грунте')

    if layers is not None:
        layer_colors  = ['#ffe8c0', '#b0b0b0']
        drawn_labels  = set()
        x_acc         = 0.0
        total         = sum(t for _, t in layers)
        repeats       = int(X_MAX_SIM / total) + 2
        for _ in range(repeats):
            for li, (soil, thick) in enumerate(layers):
                lbl = soil['label'] if soil['label'] not in drawn_labels else ''
                ax.axvspan(x_acc, x_acc + thick,
                           alpha=0.25, color=layer_colors[li % 2], label=lbl)
                if lbl:
                    drawn_labels.add(soil['label'])
                x_acc += thick
                if x_acc >= X_MAX_SIM:
                    break
            if x_acc >= X_MAX_SIM:
                break

    for col, (V0, Qk) in zip(colors5, TRAJ_CASES):
        h = trajectories.get((V0, Qk))
        if h is None:
            continue
        ax.plot(h['xf'], h['Vf'], label=f'перед.: V0={V0}, Qk={Qk}°',
                color=col, linewidth=2)
        ax.plot(h['xa'], h['Va'], color=col, linewidth=1.5, linestyle='--',
                label=f'задн.: V0={V0}, Qk={Qk}°')
    ax.axvline(x=X_REQUIRED, color='red', linestyle='--',
               linewidth=1.8, label=f'x_треб = {X_REQUIRED} м')
    ax.set_xlim(left=-L_FORE)
    ax.set_xlabel('Глубина (вершина носа / передний торец задней части), м')
    ax.set_ylabel('Скорость, м/с')
    ax.set_title(f'Изменение скорости частей зонда в грунте\n{soil_name}')
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()

    # ── 7. V_min(Qk) ─────────────────────────────────────────────
    V_min_np   = _vmin_curve(rg)
    valid_mask = ~np.isnan(V_min_np)
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 7 — V_min(Qk)')
    ax.plot(Qka, V_min_np, '-', color='navy', linewidth=2,
            label=f'V_min для x ≥ {X_REQUIRED} м')
    ax.fill_between(Qka, np.where(valid_mask, V_min_np, 136), 136,
                    alpha=0.15, color='red',   label='Внедрение невозможно')
    ax.fill_between(Qka, 50,
                    np.where(valid_mask & (V_min_np > 50), V_min_np, 50),
                    alpha=0.15, color='green', label='Внедрение обеспечено')
    _design_mark(ax, color='black')
    ax.set_xlim(10, 90)
    ax.set_ylim(45, 140)
    ax.set_xlabel('Угол раствора конуса, °')
    ax.set_ylabel('Минимальная скорость внедрения, м/с')
    ax.set_title(f'Минимальная скорость для x ≥ {X_REQUIRED} м\n{soil_name}')
    ax.legend(fontsize=11)
    ax.grid(True)
    plt.tight_layout()


def plot_mixed_comparison(mixed_results):
    n   = len(mixed_results)
    nc  = 2
    nr  = (n + 1) // 2
    V0a = np.array(V0_VALUES, dtype=float)
    Qka = np.array(QK_VALUES,  dtype=float)

    fig, axes = plt.subplots(nr, nc, figsize=(18, 6 * nr))
    fig.canvas.manager.set_window_title('Сравнение слоистых — тепловые карты')
    axes = np.atleast_1d(axes).flatten()
    vmax_global = min(max(np.nanmax(r['x_fore']) for r in mixed_results.values()), X_MAX_SIM)

    for ax, (sname, r) in zip(axes, mixed_results.items()):
        rg = np.ma.masked_invalid(r['x_fore'])
        pcm = ax.pcolormesh(Qka, V0a, rg, cmap=_cmap('jet'), shading='auto',
                            vmin=0, vmax=vmax_global)
        fig.colorbar(pcm, ax=ax, label='Глубина, м')
        if rg.count() and rg.max() >= X_REQUIRED:
            cs = ax.contour(Qka, V0a, rg, levels=[X_REQUIRED], colors='white', linewidths=2)
            ax.clabel(cs, fmt=f'{X_REQUIRED} м', fontsize=10, colors='white')
        ax.set_xlabel('Угол конуса, °')
        ax.set_ylabel('V$_0$, м/с')
        ax.set_title(sname, fontsize=11)
        ax.grid(alpha=0.2, color='white')
        _design_mark(ax)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle(
        f'Слоистые грунты Венеры — глубина передней части  (x_треб = {X_REQUIRED} м)',
        fontsize=13, fontweight='bold')
    plt.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(13, 7))
    fig2.canvas.manager.set_window_title('Сравнение слоистых — V_min(Qk)')
    colors_mix = plt.cm.Set2(np.linspace(0, 1, n))
    for col, (sname, r) in zip(colors_mix, mixed_results.items()):
        ax2.plot(Qka, _vmin_curve(r['x_fore']), '-', linewidth=2, color=col, label=sname)
    _design_mark(ax2, color='black')
    ax2.axhline(y=50,  color='black', linestyle=':',  linewidth=1, label='V$_{0,min}$ = 50 м/с')
    ax2.axhline(y=135, color='black', linestyle='--', linewidth=1, label='V$_{0,max}$ = 135 м/с')
    ax2.set_xlim(10, 90)
    ax2.set_ylim(45, 145)
    ax2.set_xlabel('Угол раствора конуса, °')
    ax2.set_ylabel('Минимальная скорость внедрения, м/с')
    ax2.set_title(f'Сравнение V_min(Qk) для слоистых грунтов  (x_треб = {X_REQUIRED} м)')
    ax2.legend(fontsize=10)
    ax2.grid(True)
    plt.tight_layout()


# ─────────────────────────────────────────────────────────────────
#  ГЛАВНАЯ ПРОГРАММА
# ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    n_cpu = multiprocessing.cpu_count()
    n_V0  = len(V0_VALUES)
    n_Qk  = len(QK_VALUES)

    print(f'Доступно процессоров : {n_cpu}')
    print(f'Размер сетки         : {n_V0} x {n_Qk} = {n_V0 * n_Qk} вариантов')
    print(f'V0  = {V0_VALUES[0]}..{V0_VALUES[-1]} м/с  (шаг {V0_STEP} м/с)')
    print(f'Qk  = {QK_VALUES[0]}..{QK_VALUES[-1]} °    (шаг {QK_STEP} °)')
    print(f'Корпус: L = {L_TOT} м, передняя часть {L_FORE} м / {M_FORE} кг, '
          f'задняя {L_TOT - L_FORE:.2f} м / {M_AFT} кг')
    print(f'D трубы = {D_BODY} м, D торца = {D_TIP} м, D отверстия = {D_HOLE} м '
          f'({"открыто" if HOLE_OPEN else "забито"}), D юбки ≤ {D_SKIRT} м')
    gd = geometry(QK_DESIGN)
    print(f'Проект Qk = {QK_DESIGN}°: нос {gd["L_nose"]:.3f} м, торец Ø{2*gd["r_tip"]:.3f} м, '
          f'юбка {gd["L_skirt"]:.3f} м, Ø{2*gd["r_skirt"]:.3f} м')
    print(f'Требуемая глубина    : {X_REQUIRED} м\n')

    total_start = time.time()

    for soil_name, props in PURE_SOILS.items():
        print('=' * 62)
        print(f'Грунт : {soil_name}')
        print('=' * 62)
        res, traj = run_grid([(props, float('inf'))], n_cpu)
        print(f'  Макс. перегрузка передней части: {np.nanmax(res["g_fore"]):.1f} g')
        print(f'  Макс. перегрузка задней части  : {np.nanmax(res["g_aft"]):.1f} g')
        plot_soil(soil_name, res, traj, layers=None)

    mixed_results = {}
    for soil_name, props in MIXED_SOILS.items():
        print('=' * 62)
        layers    = props['layers']
        layer_str = ' / '.join(f"{s['label']} {t} м" for s, t in layers)
        print(f'Слоистый : {layer_str}  (циклически)')
        print('=' * 62)
        res, traj = run_grid(layers, n_cpu)
        print(f'  Макс. перегрузка передней части: {np.nanmax(res["g_fore"]):.1f} g')
        print(f'  Макс. перегрузка задней части  : {np.nanmax(res["g_aft"]):.1f} g')
        mixed_results[soil_name] = res
        plot_soil(soil_name, res, traj, layers=layers)

    plot_mixed_comparison(mixed_results)

    print(f'\nОбщее время: {time.time() - total_start:.1f} с')
    plt.show()
