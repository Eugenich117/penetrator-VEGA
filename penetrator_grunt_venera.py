"""
=====================================================================
 МОДЕЛИРОВАНИЕ ВНЕДРЕНИЯ ЗОНДА-ПЕНЕТРАТОРА В ГРУНТ ВЕНЕРЫ
 Модель локального взаимодействия (Понселе / расширение полости)
 шаг Qk = 0.5°, шаг V0 = 1 м/с

 Геометрия по чертежу «Зонд 1200 мм, наплыв 10°, кормовой обтекатель»:
   0 ... 270 мм    острый носовой конус, r = 0 ... 60 мм (при Qk = 25°)
   270 ... 570 мм  цилиндр Ø120
   570 ... 710 мм  наплыв 10°, Ø120 -> Ø170
   710 ... 885 мм  цилиндр Ø170
   885 ... 1200 мм тормозная юбка 12.5°, Ø170 -> Ø310
   1200 ... 1355 мм кормовой обтекатель (в грунт не врезается, в тени юбки)
 Варьируется только угол носового конуса Qk; наплыв и юбка — по чертежу.
 Стык частей — по началу наплыва (570 мм): передняя часть Ø120
 уходит вниз сама, задняя (наплыв + юбка) тормозится отдельно.

 Закон сопротивления (нормальное давление на элемент поверхности):
   p_n = R + rho * V_n^2,   V_n = V * sin(alpha),   alpha — полуугол
   осевая сила конуса  = S_проекции * p_n * (1 + mu * ctg(alpha))
   плоский торец       = S * (R + rho * V^2)
   боковая поверхность = S_бок * f_s * R  (трение скольжения по стенке)
   R — сопротивление внедрению: для осадка из измерений пенетрометра
   «Венеры-13», для базальта R = S * sigma_c (Форрестол).
 Параллелизм: pool.starmap — без Pipe, работает на Windows и macOS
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
#  ПАРАМЕТРЫ ПЕНЕТРАТОРА (по чертежу, размеры в метрах)
# ─────────────────────────────────────────────────────────────────
MASS    = 140.0          # полная масса зонда, кг                (ДОПУЩЕНИЕ: на чертеже не указана)
M_FORE  = 60.0           # масса отделяемой передней части, кг   (ДОПУЩЕНИЕ)
M_AFT   = MASS - M_FORE  # масса задней части, кг

R_FORE   = 0.060         # радиус передней части (Ø120)
R_AFT    = 0.085         # радиус задней части за наплывом (Ø170)
R_SKIRT  = 0.155         # радиус среза юбки (Ø310)

Z_NOSE_DRAW = 0.270      # длина носового конуса на чертеже (Qk = 25°)
Z_JOINT  = 0.570         # стык частей = начало наплыва
Z_FLARE1 = 0.710         # конец наплыва
Z_SKIRT0 = 0.885         # начало юбки
L_TOT    = 1.200         # срез юбки (длина корпуса без обтекателя)
H_DOME   = 0.15485       # высота кормового обтекателя (только для рисунка)
X_CM     = 0.621         # центр масс по чертежу (для рисунка)
X_CP     = 0.863         # центр давления по чертежу (для рисунка)

L_FORE  = Z_JOINT        # длина передней части

QK_DESIGN = 2.0 * m.degrees(m.atan(R_FORE / Z_NOSE_DRAW))  # = 25.06°, полный угол носа

G_VENUS = 8.87
G0      = 9.81   # стандартное g для нормировки перегрузки, м/с²

# ─────────────────────────────────────────────────────────────────
#  СВОЙСТВА БАЗОВЫХ ГРУНТОВ (по данным посадок «Венера» и «Вега»)
#  R    — сопротивление внедрению (статическое давление на нос), Па
#  rho_s — плотность грунта, кг/м³
#  mu   — коэффициент трения на конических поверхностях (ДОПУЩЕНИЕ)
#  f_s  — отношение трения по боковой поверхности к R
#         (для грунта по аналогии с CPT ≈ 1–3 %, для скалы ≈ 0)
#
#  ОСАДОК, место посадки «Венеры-13» (Kemurdzhian et al., 1983;
#  Basilevsky et al., 2004):
#    несущая способность по пенетрометру 2.6–10 кгс/см² = 0.26–1.0 МПа,
#    по перегрузке при посадке 4–5 кгс/см² = 0.4–0.5 МПа,
#    плотность 1.4–1.5 г/см³, пористость 50–60 % (слабый туф / пепел).
#    Несущая способность пенетрометра — это и есть R для конуса,
#    принята верхняя граница 1.0 МПа (консервативно для глубины).
#    Обзор Space Sci. Rev. (2023) даёт для того же грунта 1.3–5 МПа —
#    для проверки по верхней оценке задайте R_SEDIMENT = 5e6.
#
#  БАЗАЛЬТ (коренная порода), «Венера-14», «Вега-2», «Венера-10»:
#    прочность на сжатие 31–126 МПа (Венера-14), ≈ 58 МПа (Вега-2) —
#    вдвое ниже земных базальтов (выветрелая, пористая порода);
#    плотность 2.6 г/см³ (Вега-2), 2.8 г/см³ (Венера-10).
#    Принято fc = 60 МПа, rho = 2600 кг/м³;
#    R = S * fc, S = 82 * fc^(-0.544) — эмпирика Форрестола.
# ─────────────────────────────────────────────────────────────────
def forrestal_S(sigma_c):
    return 82.0 * (sigma_c / 1e6) ** (-0.544)

R_SEDIMENT = 1.0e6       # сопротивление осадка, Па  (диапазон 0.26–1.0 МПа, верхняя оценка 5 МПа)
FC_BASALT  = 60.0e6      # прочность базальта на сжатие, Па (диапазон 31–126 МПа)

SEDIMENT = {'R': R_SEDIMENT, 'rho_s': 1500.0,
            'mu': 0.10, 'f_s': 0.02, 'label': 'Осадок'}
BASALT   = {'R': forrestal_S(FC_BASALT) * FC_BASALT, 'rho_s': 2600.0,
            'mu': 0.10, 'f_s': 0.0,  'label': 'Базальт'}

# ─────────────────────────────────────────────────────────────────
#  ОДНОРОДНЫЕ ГРУНТЫ
# ─────────────────────────────────────────────────────────────────
PURE_SOILS = {
    f'Осадок (Венера-13,  R = {R_SEDIMENT/1e6:g} МПа)':          SEDIMENT,
    f'Базальт (Венера-14 / Вега-2,  σ_c = {FC_BASALT/1e6:g} МПа)': BASALT,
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
#  ПАРАМЕТРЫ СЛОЯ ДЛЯ ЗАКОНА СОПРОТИВЛЕНИЯ
#  Исправлено: прочностной член не умножается на sin²(alpha).
#  Для конуса без трения осевая проекция нормального давления
#  по всей поверхности равна S_проекции * p_n, поэтому от угла
#  зависит только динамический член (через V_n = V sin(alpha)).
# ─────────────────────────────────────────────────────────────────
def layer_params(soil):
    """(R, rho, mu, f_s) для одного слоя."""
    return (soil['R'], soil['rho_s'], soil['mu'], soil['f_s'])


# ─────────────────────────────────────────────────────────────────
#  ГЕОМЕТРИЯ ЗОНДА
#  Координата z отсчитывается от вершины носа назад вдоль оси.
#  Участок = (вид, z0, z1, r0, r1, tg_alpha)
#     FLAT — плоское кольцо r0..r1 в сечении z0
#     CONE — конус от (z0, r0) до (z1, r1), tg_alpha = (r1 - r0)/(z1 - z0)
#     CYL  — цилиндр радиуса r0 от z0 до z1 (только трение)
#  При остром угле носовой конус может не поместиться до стыка —
#  тогда он усекается плоским торцом.
# ─────────────────────────────────────────────────────────────────
FLAT, CONE, CYL = 0, 1, 2


def geometry(Qk_deg):
    t = m.tan((Qk_deg / 2.0) * cToRad)
    L_nose = R_FORE / t
    fore = []
    if L_nose > Z_JOINT:                       # не помещается — усечение
        L_nose = Z_JOINT
        r_tip = R_FORE - L_nose * t
        fore.append((FLAT, 0.0, 0.0, 0.0, r_tip, m.inf))
    else:
        r_tip = 0.0
    fore.append((CONE, 0.0, L_nose, r_tip, R_FORE, t))
    if L_nose < Z_JOINT:
        fore.append((CYL, L_nose, Z_JOINT, R_FORE, R_FORE, 0.0))

    t_fl = (R_AFT - R_FORE) / (Z_FLARE1 - Z_JOINT)
    t_sk = (R_SKIRT - R_AFT) / (L_TOT - Z_SKIRT0)
    aft = [(CONE, Z_JOINT,  Z_FLARE1, R_FORE, R_AFT,   t_fl),   # наплыв
           (CYL,  Z_FLARE1, Z_SKIRT0, R_AFT,  R_AFT,   0.0),    # цилиндр Ø170
           (CONE, Z_SKIRT0, L_TOT,    R_AFT,  R_SKIRT, t_sk)]   # юбка
    return {'fore': fore, 'aft': aft, 'L_nose': L_nose, 'r_tip': r_tip,
            'alpha_flare': m.degrees(m.atan(t_fl)),
            'alpha_skirt': m.degrees(m.atan(t_sk))}


# ─────────────────────────────────────────────────────────────────
#  СИЛА СОПРОТИВЛЕНИЯ
#  x — глубина вершины носа (для задней части — «виртуальная» вершина).
#  Учитывается только погружённая часть участка; каждый элемент
#  тормозится грунтом того слоя, в котором он находится.
#  Задняя часть после отделения идёт по каналу Ø120, пробитому
#  передней частью: наплыв расширяет его до Ø170, юбка — до Ø310.
# ─────────────────────────────────────────────────────────────────
def make_soil(layers_spec):
    """layers_spec: tuple of (R, rho, mu, f_s, thick). Для однородного thick = inf.
    Возвращает функцию «номер слоя по глубине» и список границ слоёв."""
    thicks = [L[4] for L in layers_spec]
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


def seg_force(x, V, seg, layers, layer_at, bounds):
    kind, z0, z1, r0, r1, t = seg
    if x <= z0:
        return 0.0
    V2 = V * V
    if kind == FLAT:                              # плоский торец
        R, rho, mu, fs = layers[layer_at(x - z0)]
        return m.pi * (r1 * r1 - r0 * r0) * (R + rho * V2)
    z_end = min(z1, x)                            # погружено до z = x (поверхность)
    d_lo = x - z_end                              # верх погружённой части
    d_hi = x - z0                                 # низ (передний край участка)
    if d_hi <= d_lo:
        return 0.0
    i0 = bisect.bisect_right(bounds, d_lo)
    i1 = bisect.bisect_left(bounds, d_hi)
    cuts = [d_lo] + bounds[i0:i1] + [d_hi]
    F = 0.0
    if kind == CONE:
        s2   = t * t / (1.0 + t * t)              # sin²(alpha)
        cotg = 1.0 / t
        for da, db in zip(cuts[:-1], cuts[1:]):
            R, rho, mu, fs = layers[layer_at(0.5 * (da + db))]
            r_a = r0 + (x - db - z0) * t          # глубже -> ближе к переднему краю
            r_b = r0 + (x - da - z0) * t
            F  += m.pi * (r_b * r_b - r_a * r_a) * (R + rho * V2 * s2) * (1.0 + mu * cotg)
    else:                                         # CYL — трение по боковой поверхности
        for da, db in zip(cuts[:-1], cuts[1:]):
            R, rho, mu, fs = layers[layer_at(0.5 * (da + db))]
            F  += 2.0 * m.pi * r0 * (db - da) * fs * R
    return F


# ─────────────────────────────────────────────────────────────────
#  ВОРКЕР
#  Фаза 1 (joined): зонд целиком, сила = передняя + задняя, масса MASS.
#  Отделение: сила в стыке N = (M_FORE*F_s - M_AFT*F_n)/MASS > 0,
#  т.е. F_s/M_AFT > F_n/M_FORE — связь не держит растяжение.
#  Фаза 2: две независимые части. Если задняя догоняет переднюю —
#  неупругое соединение (сохранение импульса) и снова фаза 1.
#  Возвращает (V0, Qk, x_fore, x_aft_front, max_g_fore, max_g_aft, x_sep, hist)
# ─────────────────────────────────────────────────────────────────
def worker(V0, Qk_deg, layers_spec, want_hist):
    nan = float('nan')
    geo    = geometry(Qk_deg)
    fore   = geo['fore']
    aft    = geo['aft']
    layers = [L[:4] for L in layers_spec]
    layer_at, bounds = make_soil(layers_spec)

    def F_n(x, V):
        return sum(seg_force(x, V, s, layers, layer_at, bounds) for s in fore)

    def F_s(x, V):
        return sum(seg_force(x, V, s, layers, layer_at, bounds) for s in aft)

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
            if Fs * M_FORE > Fn * M_AFT:                    # отделение (N > 0)
                joined = False
                if m.isnan(x_sep):
                    x_sep = xf
            else:
                g = (Fn + Fs) / (MASS * G0)
                max_gf = max(max_gf, g)
                max_ga = max(max_ga, g)
                V_new, x_new = runge_kutta_4(EQ_J, {'V': Vf, 'x': xf}, DT, DX_KEYS_GRUNT)
                if V_new <= 0.0:
                    Vf = Va = 0.0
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
    spec = tuple(layer_params(s) + (t,) for s, t in layers)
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
    cm.set_bad('lightgrey')          # серым — нет данных
    return cm


def _cmap_g():
    """hot_r без белого начала: малые перегрузки не сливаются с фоном."""
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(plt.get_cmap('hot_r')(np.linspace(0.12, 1.0, 256)))
    cm.set_bad('lightgrey')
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
               label=f'Проект: Qk = {QK_DESIGN:.1f}°')


def plot_geometry(Qk_deg=QK_DESIGN):
    """Профиль зонда для проверки совпадения с чертежом."""
    geo = geometry(Qk_deg)
    zs, rs = [], []
    for kind, z0, z1, r0, r1, t in geo['fore'] + geo['aft']:
        if kind == FLAT:
            zs += [z0, z0]; rs += [r0, r1]
        else:
            zs += [z0, z1]; rs += [r0, r1]
    zs = np.array(zs) * 1000.0
    rs = np.array(rs) * 1000.0
    ph = np.linspace(-m.pi / 2, m.pi / 2, 61)
    zd = L_TOT * 1000.0 + H_DOME * 1000.0 * np.cos(ph)
    rd = R_SKIRT * 1000.0 * np.sin(ph)
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.canvas.manager.set_window_title('0 — Геометрия зонда')
    ax.plot(zs, rs, 'k-', linewidth=1.5)
    ax.plot(zs, -rs, 'k-', linewidth=1.5)
    ax.plot(zd, rd, 'k--', linewidth=1.0)
    ax.axvline(Z_JOINT * 1000.0, color='red', linestyle=':', linewidth=1.5,
               label=f'Стык частей {Z_JOINT*1000:.0f} мм')
    ax.plot(X_CM * 1000.0, 0, 'o', color='tab:blue', label=f'ЦМ {X_CM*1000:.0f} мм')
    ax.plot(X_CP * 1000.0, 0, '^', color='tab:red', label=f'ЦД {X_CP*1000:.0f} мм')
    ax.set_aspect('equal')
    ax.set_xlabel('x от носка, мм')
    ax.set_ylabel('r, мм')
    ax.set_title(f'Зонд {L_TOT*1000:.0f} мм: нос Qk = {Qk_deg:.1f}°, '
                 f'наплыв {geo["alpha_flare"]:.1f}°, юбка {geo["alpha_skirt"]:.1f}°')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.4)
    plt.tight_layout()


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
        from matplotlib.colors import LogNorm
        g = res[key]
        fig, ax = plt.subplots(figsize=(11, 6))
        fig.canvas.manager.set_window_title(f'[{tag}] {num} — Макс. перегрузка {ttl}')
        # логарифмическая шкала: в одном грунте перегрузка меняется
        # от сотен до десятков тысяч g (осадок -> удар о базальт)
        gpos = g[np.isfinite(g) & (g > 0)]
        norm = LogNorm(vmin=max(gpos.min(), 1.0), vmax=gpos.max()) if gpos.size else None
        pcm3 = ax.pcolormesh(Qka, V0a, np.ma.masked_invalid(g),
                             cmap=_cmap_g(), norm=norm, shading='auto')
        fig.colorbar(pcm3, ax=ax, label='Максимальная перегрузка, g (лог. шкала)')
        ax.set_xlabel('Угол раствора конуса, °')
        ax.set_ylabel('Скорость внедрения, м/с')
        ax.set_title(f'Макс. перегрузка {ttl} (пик: {np.nanmax(g):.0f} g)\n{soil_name}')
        ax.grid(alpha=0.2, color='white')
        _design_mark(ax)
        plt.tight_layout()

    # ── 3в. Глубина остановки задней части ───────────────────────
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f'[{tag}] 3в — Задняя часть')
    # отрицательное значение = стык частей остался выше поверхности грунта
    xa_map = np.ma.masked_where(~np.isfinite(res['x_aft']) | (res['x_aft'] < 0), res['x_aft'])
    pcm4 = ax.pcolormesh(Qka, V0a, xa_map, cmap=_cmap('viridis'), shading='auto')
    if xa_map.count() == 0:
        ax.text(50, 92, 'Стык частей не вошел в грунт\nни в одном варианте',
                ha='center', va='center', fontsize=14)
    fig.colorbar(pcm4, ax=ax, label='Глубина переднего торца задней части, м')
    ax.set_xlabel('Угол раствора конуса, °')
    ax.set_ylabel('Скорость внедрения, м/с')
    ax.set_title(f'Где остановилась задняя часть с юбкой (серым — стык выше поверхности)\n{soil_name}')
    ax.grid(alpha=0.2, color='white')
    _design_mark(ax)
    plt.tight_layout()

    # ── 4. Глубина(V0) при фиксированных углах ───────────────────
    sel_qk  = [10, 20, 25, 30, 45, 60, 90]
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
    ax.set_xlabel('Глубина (вершина носа / стык задней части), м')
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
    v_lo, v_hi = V0_VALUES[0], V0_VALUES[-1]
    ax.plot(Qka, V_min_np, '-', color='navy', linewidth=2,
            label=f'V_min для x ≥ {X_REQUIRED} м')
    # ниже V_min (или во всем диапазоне, если глубина не достигается) — недостаточно
    lower = np.where(valid_mask, V_min_np, v_hi)
    ax.fill_between(Qka, v_lo, lower, where=lower > v_lo, step='mid',
                    alpha=0.25, color='red',   label='Глубина недостаточна')
    ax.fill_between(Qka, np.where(valid_mask, V_min_np, v_hi), v_hi, where=valid_mask, step='mid',
                    alpha=0.25, color='green', label='Глубина обеспечена')
    if not valid_mask.any():
        ax.text(50, 0.5 * (v_lo + v_hi), f'x ≥ {X_REQUIRED} м не достигается\nв диапазоне {v_lo}–{v_hi} м/с',
                ha='center', va='center', fontsize=14)
    _design_mark(ax, color='black')
    ax.set_xlim(QK_VALUES[0], QK_VALUES[-1])
    ax.set_ylim(v_lo - 5, v_hi + 5)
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
    any_curve = False
    for col, (sname, r) in zip(colors_mix, mixed_results.items()):
        vm = _vmin_curve(r['x_fore'])
        any_curve |= bool(np.isfinite(vm).any())
        lbl = sname if np.isfinite(vm).any() else f'{sname} (x ≥ {X_REQUIRED} м не достигается)'
        ax2.plot(Qka, vm, '-', linewidth=2, color=col, label=lbl)
    if not any_curve:
        ax2.text(50, 95, f'Ни для одной слоистой структуры x ≥ {X_REQUIRED} м\nв диапазоне {V0_VALUES[0]}–{V0_VALUES[-1]} м/с не достигается',
                 ha='center', va='center', fontsize=14)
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
    gd = geometry(QK_DESIGN)
    print(f'Корпус: L = {L_TOT} м (+ обтекатель {H_DOME} м), стык {Z_JOINT} м')
    print(f'Передняя часть: Ø{2*R_FORE:.3f} м, {M_FORE} кг; '
          f'задняя: Ø{2*R_AFT:.3f} м, юбка Ø{2*R_SKIRT:.3f} м, {M_AFT} кг')
    print(f'Проект Qk = {QK_DESIGN:.2f}°: нос {gd["L_nose"]:.3f} м, '
          f'наплыв {gd["alpha_flare"]:.2f}°, юбка {gd["alpha_skirt"]:.2f}°')
    for s in (SEDIMENT, BASALT):
        print(f'{s["label"]}: R = {s["R"]/1e6:.1f} МПа, rho = {s["rho_s"]:g} кг/м³, '
              f'mu = {s["mu"]}, f_s = {s["f_s"]}')
    print(f'Требуемая глубина    : {X_REQUIRED} м\n')

    plot_geometry()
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
