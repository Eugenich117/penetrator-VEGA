"""
Спуск пенетратора как твёрдого тела (6 степеней свободы): вращение Венеры, стохастический
ветер, закрутка аппарата вокруг продольной оси.

Режимы (MODE):
  "single" — одна траектория: угол атаки, закрутка и резонанс, сравнение с 3-DOF;
  "mc"     — Монте-Карло для нескольких скоростей закрутки SPINS_RPS на ОДНИХ И ТЕХ ЖЕ
             реализациях (НУ, ветер, начальный крен) — метод общих случайных чисел;
  "scan"   — перебор начальной закрутки: где проходит резонанс и какой угол атаки он даёт.

Запуск:  python "Спуск 6DOF вращение.py"            (графики на экран)
         python "Спуск 6DOF вращение.py" --no-show  (графики в PNG)

Нужны файлы venus_wind.py, descent_core.py, descent_6dof.py, probe_geometry.py в той же папке.
Геометрия зонда задаётся в блоке «Геометрия зонда» (GEOMETRY, CUSTOM_SECTIONS).
"""
import math as m
import multiprocessing
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

import descent_core as dc
import descent_6dof as d6
import probe_geometry as pg
from venus_wind import VenusWindModel, downwind_azimuth

# ---------------------------------------------------------------------------
# Параметры
# ---------------------------------------------------------------------------
MODE = "single"                 # "single", "mc", "scan"
N_RUNS = 30                     # реализаций на каждую закрутку (режим "mc")
BASE_SEED = 2026
SPIN_RPS = 2.0                 # об/с, начальная закрутка: пенетраторы «Марс-96» — 1,25 об/с
SPINS_RPS = [0.0, 1.25, 2.5]    # режим "mc": какие закрутки сравнивать
SCAN_RPS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]

WIND_ON = True
dc.PLOT_Z_MIN_HALF_M = 1000.0   # ось бокового отклонения Z не уже ±1 км; None — автомасштаб matplotlib
dc.PLOT_3D_TRUE_SCALE = True    # 3D-траектория в одном масштабе по осям; False — как раньше
ROTATION_ON = True              # вращение Венеры
# Район посадки. SURFACE_H_M — высота поверхности над средним радиусом Венеры (6051,8 км):
# расчёт останавливается на этой высоте (внедрение). Гора Максвелла — самая высокая точка
# Венеры: ≈ 11 км, 65,2° с. ш., 3,3° в. д.
SURFACE_H_M = 11_000.0
TARGET_LAT_DEG = 65.2           # точка падения (широта, долгота), град
TARGET_LON_DEG = 3.3
AIM_AT_TARGET = True            # True — точка входа (на 125 км) подбирается так, чтобы номинальная
                                #  траектория (средние V0 и θ0, без ветра) пришла в TARGET;
                                #  False — вход в точке LATITUDE_DEG, LONGITUDE_DEG
LATITUDE_DEG = 0.0              # точка входа при AIM_AT_TARGET = False
LONGITUDE_DEG = 0.0
V0_RANGE = (10_900.0, 11_100.0)
TETTA0_RANGE_DEG = (-21.0, -19.0)
H_ALIGN = (60_000.0, 100_000.0)  # азимут входа — по климатическому ветру в этом слое

# ---------------------------------------------------------------------------
# Геометрия зонда
#   GEOMETRY = "probe_1200" — зонд 1200 мм с чертежа Probe_1200.png (probe_geometry.probe_1200);
#              "custom"     — свой профиль CUSTOM_SECTIONS (ниже), всё считается по нему;
#              "cone"       — прежний вариант: один конус, Cx_cone, моменты инерции «Марс-96»
#                             и x_st из Body по умолчанию (результаты как раньше).
# Для "probe_1200" и "custom" из профиля считаются d_ref, S, C_A(M), C_Nα, x_цм, x_цд,
# x_st, Ix, It, C_mq (см. шапку probe_geometry.py).
# ---------------------------------------------------------------------------
GEOMETRY = "probe_1200"
MASS_KG = 140.0                 # полная масса аппарата, кг
SKIRT_MASS_KG = 6.0             # масса металлической юбки (оболочка), кг — оценка
FAIRING_HALF_ANGLE_DEG = 10.0   # наплыв вместо уступа Ø170 -> Ø120, полуугол, град (10° -> 141,8 мм,
                                #  берётся из цилиндра Ø120); None — плоский уступ, как на чертеже
AFT_DOME_HEIGHT_MM = 154.85     # сферический обтекатель на кормовом торце юбки, высота, мм:
                                #  154,85 — полусфера (аппарат длиннее на 155 мм); None — плоский торец
AFT_DOME_MASS_KG = 1.5          # масса обтекателя (тонкая оболочка), кг — оценка
Y_CM_M = 0.0009                 # поперечное смещение ЦМ, м
CLP = 0.0                       # демпфирование крена
BASE_DRAG = True                # донное сопротивление в C_A (у прежнего Cx_cone его нет)
CX_MODEL = "smooth"             # модель C_A(M) для "probe_1200"/"custom":
                                #  "smooth" — формула по углам и площадям профиля (по умолчанию),
                                #  "legacy" — прежняя формула Cx_cone по элементам

# Свой профиль: участки ОТ КОРМЫ К НОСКУ, размеры в мм (как на чертеже).
#   pg.Section(длина, D_корма, D_нос, name=..., fill="solid"|"shell", mass=кг|None)
#   pg.cylinder(длина, D), pg.cone_by_angle(D_корма, D_нос, полный_угол_град)
# Уступ между участками разного диаметра появляется сам. Участки без mass делят
# остаток массы пропорционально объёму; оболочке (fill="shell") масса нужна явно.
CUSTOM_SECTIONS = [
    pg.cone_by_angle(309.7, 170.0, 25.0, name="юбка", fill="shell", mass=SKIRT_MASS_KG),
    pg.cylinder(174.4, 170.0, name="цилиндр Ø170"),
    pg.cylinder(440.0, 120.0, name="цилиндр Ø120"),
    pg.cone_by_angle(120.0, 0.0, 25.0, name="носовой конус"),
]
POINT_MASSES = []               # точечные массы приборов на оси: [(x от носка, м; кг), ...]

# Прежняя геометрия (GEOMETRY = "cone"): полуугол в градусах, длина и малый радиус фиксированы.
CONE_HALF_ANGLE_DEG = 12.5
CONE_LENGTH_M = 0.73
CONE_SMALL_RADIUS_M = 0.01
if not 0.0 < CONE_HALF_ANGLE_DEG < 90.0:
    raise ValueError("Полуугол конуса должен быть больше 0° и меньше 90°.")
CONE_HALF_ANGLE_RAD = m.radians(CONE_HALF_ANGLE_DEG)
CONE_BASE_RADIUS_M = CONE_SMALL_RADIUS_M + CONE_LENGTH_M * m.tan(CONE_HALF_ANGLE_RAD)

if GEOMETRY == "cone":
    GEOM = None
    BODY = d6.Body(mass=MASS_KG, cone_half_angle_deg=CONE_HALF_ANGLE_DEG, d_ref=2 * CONE_BASE_RADIUS_M)
elif GEOMETRY in ("probe_1200", "custom"):
    if GEOMETRY == "probe_1200":
        GEOM = pg.probe_1200(total_mass=MASS_KG, skirt_mass=SKIRT_MASS_KG,
                             point_masses=POINT_MASSES, base_drag=BASE_DRAG,
                             cx_model=CX_MODEL, fairing_half_angle_deg=FAIRING_HALF_ANGLE_DEG,
                             aft_dome_height_mm=AFT_DOME_HEIGHT_MM, aft_dome_mass=AFT_DOME_MASS_KG)
    else:
        GEOM = pg.ProbeGeometry(CUSTOM_SECTIONS, total_mass=MASS_KG, name="Свой профиль",
                                point_masses=POINT_MASSES, base_drag=BASE_DRAG,
                                cx_model=CX_MODEL)
    BODY = d6.Body(**GEOM.body_kwargs(), y_cm=Y_CM_M, clp=CLP)
else:
    raise ValueError(f"GEOMETRY: {GEOMETRY!r}")

WIND_LAT_DEG = TARGET_LAT_DEG if AIM_AT_TARGET else LATITUDE_DEG
WIND_MODEL = VenusWindModel(latitude_deg=WIND_LAT_DEG)   # ветер — по широте района посадки
ENTRY_LAT_DEG, ENTRY_LON_DEG = LATITUDE_DEG, LONGITUDE_DEG  # уточняется aim_entry()
ALPHA_VALID_DEG = 30.0          # выше — линейная аэродинамика (C_N = C_Nα sinα) недостоверна


def Cx_cone(r2, M, Qk):
    if M < 0.8:
        Cx_form = 0.8 * m.sin(Qk) ** 2
        Re_approx = 1e6
        Cx_friction = 0.074 / Re_approx ** 0.2 * (CONE_LENGTH_M / (2 * r2))
        return min((Cx_form + Cx_friction) * (0.7 + 0.3 * (M / 0.8)), 1.0)
    elif M < 1.2:
        Cx_subsonic = 0.8 * m.sin(Qk) ** 2
        Cx_supersonic = 2.0 * m.sin(Qk) ** 2 / m.sqrt(M ** 2 - 0.5)
        t = (M - 0.8) / 0.4
        peak_factor = 1.0 + 2.0 * m.sin(m.pi * (M - 0.9) / 0.2) ** 2
        return min(Cx_subsonic + (Cx_supersonic - Cx_subsonic) * t * peak_factor, 2.5)
    elif M < 5.0:
        beta = m.sqrt(M ** 2 - 1)
        Cx_pressure = 2.0 * m.sin(Qk) ** 2 / beta * m.sin(Qk)
        Cx_friction = 0.03 / (M * 1e6) ** 0.2 * (CONE_LENGTH_M / (2 * r2))
        return min(Cx_pressure + Cx_friction, 1.5)
    else:
        Cx_newton = 2.0 * m.sin(Qk) ** 2
        compression_factor = 1.0 + 0.5 / (1.4 * M ** 2 * m.sin(Qk) ** 2)
        return min(Cx_newton * compression_factor, 2.0)


def cx_func(Mach, h):
    """Осевой Cx для 3-DOF и 6-DOF. Высота учитывается через местное число Маха."""
    if GEOM is not None:
        return GEOM.cx(Mach)
    return Cx_cone(CONE_BASE_RADIUS_M, Mach, CONE_HALF_ANGLE_RAD)


# ---------------------------------------------------------------------------
def draw(seed):
    """Случайные величины одной реализации: НУ, ветер, начальный крен."""
    rng = np.random.default_rng(seed)
    V0 = rng.uniform(*V0_RANGE)
    tetta0 = rng.uniform(*TETTA0_RANGE_DEG) * dc.cToRad
    wind = WIND_MODEL.sample(rng)
    roll0 = rng.uniform(0.0, 2 * m.pi)
    return V0, tetta0, wind, roll0


def run6(task):
    i, seed, spin_rps = task
    V0, tetta0, wind, roll0 = draw(seed)
    psi0 = downwind_azimuth(*WIND_MODEL.mean_vector(*H_ALIGN))
    p = d6.Params6(V0=V0, tetta0=tetta0, azimuth=psi0, lat0=ENTRY_LAT_DEG * dc.cToRad,
                   lon0=ENTRY_LON_DEG * dc.cToRad, spin0=spin_rps * 2 * m.pi, roll0=roll0,
                   omega_planet=dc.OMEGA_VENUS if ROTATION_ON else 0.0, h_ground=SURFACE_H_M)
    r = d6.simulate6(p, BODY, cx_func, wind if WIND_ON else None, tag=(i, spin_rps))
    ld = r["landing"]
    hi = r["H"] > 60_000
    r["alpha_max_hi"] = float(r["alpha"][hi].max())
    r["alpha_max_lo"] = float(r["alpha"][~hi].max())
    print(f"[{i:3d}] p0 = {spin_rps:4.2f} об/с: L = {ld['L'] / 1e3:7.2f} км, Z = {ld['Z'] / 1e3:7.3f} км, "
          f"V = {ld['V']:5.2f} м/с, α у поверхности = {ld['alpha']:5.2f}°, max α выше/ниже 60 км = "
          f"{r['alpha_max_hi']:5.1f}° / {r['alpha_max_lo']:5.1f}°; точка падения "
          f"{ld['lat'] * dc.cToDeg:6.2f}° с. ш., {ld['lon'] * dc.cToDeg:6.2f}° в. д., t = {ld['t']:.0f} с", flush=True)
    return r


def run3(seed):
    V0, tetta0, wind, _ = draw(seed)
    psi0 = downwind_azimuth(*WIND_MODEL.mean_vector(*H_ALIGN))
    p = dc.DescentParams(mass=BODY.mass, S=BODY.S, V0=V0, tetta0=tetta0, azimuth=psi0,
                         lat0=ENTRY_LAT_DEG * dc.cToRad, lon0=ENTRY_LON_DEG * dc.cToRad,
                         omega_planet=dc.OMEGA_VENUS if ROTATION_ON else 0.0, h_ground=SURFACE_H_M)
    return dc.simulate(p, cx_func, wind if WIND_ON else None)


def aim_entry():
    """Точка входа, из которой номинальная траектория (средние V0 и θ0, без ветра, 3-DOF)
    приходит в TARGET. Простая итерация: сдвигаем вход на промах по широте и долготе."""
    lat, lon = TARGET_LAT_DEG, TARGET_LON_DEG
    psi0 = downwind_azimuth(*WIND_MODEL.mean_vector(*H_ALIGN))
    for _ in range(4):
        p = dc.DescentParams(mass=BODY.mass, S=BODY.S, V0=float(np.mean(V0_RANGE)),
                             tetta0=float(np.mean(TETTA0_RANGE_DEG)) * dc.cToRad, azimuth=psi0,
                             lat0=lat * dc.cToRad, lon0=lon * dc.cToRad, dt=0.05,
                             omega_planet=dc.OMEGA_VENUS if ROTATION_ON else 0.0, h_ground=SURFACE_H_M)
        ld = dc.simulate(p, cx_func, None)["landing"]
        dlat = TARGET_LAT_DEG - ld["lat"] * dc.cToDeg
        dlon = (TARGET_LON_DEG - ld["lon"] * dc.cToDeg + 180.0) % 360.0 - 180.0
        lat, lon = lat + dlat, lon + dlon
        if abs(dlat) < 1e-4 and abs(dlon) < 1e-4:
            break
    miss = m.hypot(dlat, dlon * m.cos(m.radians(TARGET_LAT_DEG))) * dc.cToRad * dc.Rb
    print(f"Наведение: вход на {lat:.3f}° с. ш., {lon:.3f}° в. д., азимут {psi0 * dc.cToDeg:.1f}°; "
          f"номинальный промах {miss:.0f} м; цель {TARGET_LAT_DEG}° с. ш., {TARGET_LON_DEG}° в. д., "
          f"высота поверхности {SURFACE_H_M / 1000:g} км")
    return lat, lon


def set_entry(lat, lon):
    """Точка входа для этого процесса (передаётся в процессы пула через initializer)."""
    global ENTRY_LAT_DEG, ENTRY_LON_DEG
    ENTRY_LAT_DEG, ENTRY_LON_DEG = lat, lon


def report_body():
    b = BODY
    if GEOM is not None:
        GEOM.describe()
    cna = f"C_Nα = {b.cn_alpha:.3f}" if b.cn_alpha is not None else f"C_Nα/C_A = {b.cn_alpha_ratio:.3f}"
    print(f"Аппарат: m = {b.mass} кг, d = {b.d_ref:.4f} м, Ix = {b.Ix:.3f}, It = {b.It:.3f} кг·м², "
          f"θ нос = {b.cone_half_angle_deg:.2f}°, x_st = {b.x_st:.4f} м, y_cm = {b.y_cm * 1000:.2f} мм, {cna}, "
          f"C_mq = {b.cmq:.2f}, C_lp = {b.clp}")
    for Mach, lab in ((10.0, "гиперзвук"), (0.1, "дозвук")):
        CA = cx_func(Mach, 0.0)
        c = b.stability_criterion(CA)
        print(f"  критерий динамической устойчивости ({lab}, M = {Mach:g}, C_A = {CA:.4f}): {c:+.3f} -> "
              f"{'колебания затухают' if c > 0 else 'КОЛЕБАНИЯ РАСТУТ'}")
    if b.y_cm:
        CA = cx_func(10.0, 0.0)
        print(f"  балансировочный угол от смещения ЦМ (M = 10): "
              f"{m.degrees(m.atan(b.y_cm * CA / (b.x_st * b.CNa(CA)))):.2f}°")


def save_or_show(name, show):
    plt.subplots_adjust(left=0.15, right=0.95, top=0.9, bottom=0.15)
    plt.grid(True)
    if show:
        plt.show()
    else:
        plt.savefig(name, dpi=130)
        plt.close()


def warn_alpha(results):
    bad = [r for r in results if max(r["alpha_max_hi"], r["alpha_max_lo"]) > ALPHA_VALID_DEG]
    if bad:
        print(f"\nВНИМАНИЕ: в {len(bad)} из {len(results)} траекторий угол атаки превышал {ALPHA_VALID_DEG:.0f}°: "
              "аэродинамика с линейной нормальной силой там недостоверна, а сам факт — признак "
              "резонанса или динамической неустойчивости.")


# ---------------------------------------------------------------------------
def mode_single(show):
    seed = np.random.SeedSequence(BASE_SEED).spawn(1)[0]
    r = run6((0, seed, SPIN_RPS))
    r3 = run3(seed)
    l3 = r3["landing"]
    print(f"  3-DOF (α = 0):  L = {l3['L'] / 1e3:7.2f} км, Z = {l3['Z'] / 1e3:7.3f} км, V = {l3['V']:5.2f} м/с, t = {l3['t']:.1f} с")
    print(f"  6-DOF:          t = {r['landing']['t']:.1f} с; max ω_res = {np.nanmax(r['omega_res']):.2f} рад/с "
          f"= {np.nanmax(r['omega_res']) / (2 * m.pi):.2f} об/с")
    warn_alpha([r])
    F = dc.FONT
    if GEOM is not None:
        GEOM.plot()
        save_or_show("6dof_geometry.png", show)
    plt.figure()
    plt.plot(r["alpha"], r["H"] / 1000, "k", lw=0.8)
    plt.title("Пространственный угол атаки", **F)
    plt.xlabel("α, град", **F)
    plt.ylabel("Высота, км", **F)
    save_or_show("6dof_alpha_h.png", show)

    sel = r["T"] < 200
    plt.figure()
    plt.plot(r["T"][sel], r["p_rps"][sel] * 2 * m.pi, "k", label="закрутка p")
    plt.plot(r["T"][sel], r["omega_res"][sel], "r", label=r"$\omega_n/\sqrt{1-I_x/I_t}$")
    plt.plot(r["T"][sel], r["alpha"][sel] / 10, color="0.6", lw=0.8, label="α / 10, град")
    plt.title("Резонанс: закрутка и частота колебаний", **F)
    plt.xlabel("Время, с", **F)
    plt.ylabel("рад/с", **F)
    plt.legend()
    save_or_show("6dof_resonance.png", show)

    plt.figure()
    plt.plot(r3["L"] / 1000, r3["Z"] / 1000, "b", label="3-DOF (α = 0)")
    plt.plot(r["L"] / 1000, r["Z"] / 1000, "k", label=f"6-DOF, закрутка {SPIN_RPS} об/с")
    plt.title("Проекция траектории на поверхность", **F)
    plt.xlabel("Дальность L, км", **F)
    plt.ylabel("Боковое отклонение Z, км", **F)
    lim = dc.z_limits([r["Z"], r3["Z"]], 1e-3)
    if lim:
        plt.ylim(*lim)
    plt.legend()
    save_or_show("6dof_plan.png", show)
    dc.plot_standard_set([r], show=show, prefix=None if show else "6dof")


def ellipse(L, Z):
    C = np.cov(np.vstack([L, Z]))
    w, v = np.linalg.eigh(C)
    a = np.linspace(0, 2 * np.pi, 200)
    e = v @ (3 * np.sqrt(np.maximum(w, 0))[:, None] * np.vstack([np.cos(a), np.sin(a)]))
    return L.mean() + e[0], Z.mean() + e[1]


def mode_mc(show):
    seeds = np.random.SeedSequence(BASE_SEED).spawn(N_RUNS)
    tasks = [(i, s, sp) for sp in SPINS_RPS for i, s in enumerate(seeds)]
    with multiprocessing.Pool(initializer=set_entry, initargs=(ENTRY_LAT_DEG, ENTRY_LON_DEG)) as pool:
        res = pool.map(run6, tasks)
        res3 = pool.map(run3, seeds)
    groups = {sp: res[k * N_RUNS:(k + 1) * N_RUNS] for k, sp in enumerate(SPINS_RPS)}
    print("\nИтоги (одни и те же НУ, ветер и начальный крен для всех вариантов):")
    print("  вариант           M[L], км  σL, км   M[Z], км  σZ, км   M[V], м/с  max α > 60 км  max α < 60 км")
    rows = [("3-DOF, α = 0", [r["landing"] for r in res3], None)]
    rows += [(f"6-DOF, {sp:4.2f} об/с", [r["landing"] for r in g], g) for sp, g in groups.items()]
    plt.figure()
    for name, lands, g in rows:
        L = np.array([x["L"] for x in lands]) / 1000
        Z = np.array([x["Z"] for x in lands]) / 1000
        V = np.array([x["V"] for x in lands])
        ah = f"{np.mean([r['alpha_max_hi'] for r in g]):6.1f}°" if g else "     —"
        al = f"{np.mean([r['alpha_max_lo'] for r in g]):6.1f}°" if g else "     —"
        print(f"  {name:16s} {L.mean():9.2f} {L.std(ddof=1):7.2f} {Z.mean():10.3f} {Z.std(ddof=1):7.3f} "
              f"{V.mean():10.2f}   {ah} (ср.)    {al} (ср.)")
        pl = plt.plot(L, Z, "o", ms=3.5, label=name)
        plt.plot(*ellipse(L, Z), color=pl[0].get_color(), lw=1)
    warn_alpha(res)
    plt.title("Рассеивание точек падения, эллипсы 3σ", **dc.FONT)
    plt.xlabel("Дальность L, км", **dc.FONT)
    plt.ylabel("Боковое отклонение Z, км", **dc.FONT)
    lim = dc.z_limits([np.array([x["Z"] for x in lands]) for _, lands, _ in rows], 1e-3)
    if lim:
        plt.ylim(*lim)
    plt.legend(fontsize=9)
    save_or_show("6dof_mc_landing.png", show)


def mode_scan(show):
    seed = np.random.SeedSequence(BASE_SEED).spawn(1)[0]
    with multiprocessing.Pool(initializer=set_entry, initargs=(ENTRY_LAT_DEG, ENTRY_LON_DEG)) as pool:
        res = pool.map(run6, [(k, seed, sp) for k, sp in enumerate(SCAN_RPS)])
    w_res = max(np.nanmax(r["omega_res"]) for r in res) / (2 * m.pi)
    print(f"\nНаибольшая резонансная частота на траектории: {w_res:.2f} об/с. Закрутка ниже неё проходит "
          f"через резонанс; выше — нет.")
    plt.figure()
    plt.plot(SCAN_RPS, [r["alpha_max_hi"] for r in res], "ko-", label="max α выше 60 км")
    plt.axvline(w_res, color="r", ls="--", label="max резонансной частоты")
    plt.title("Угол атаки от начальной закрутки", **dc.FONT)
    plt.xlabel("Начальная закрутка, об/с", **dc.FONT)
    plt.ylabel("α, град", **dc.FONT)
    plt.legend()
    save_or_show("6dof_spin_scan.png", show)


if __name__ == "__main__":
    t0 = time.time()
    show = "--no-show" not in sys.argv
    report_body()
    if AIM_AT_TARGET:
        set_entry(*aim_entry())
    {"single": mode_single, "mc": mode_mc, "scan": mode_scan}[MODE](show)
    print(f"\nВремя расчёта: {time.time() - t0:.1f} с")
