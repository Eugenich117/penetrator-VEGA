"""
verify_vega.py — верификация расширенной математической модели зонда-пенетратора
(descent_core — 3-DOF, descent_6dof — 6-DOF) по упрощённой модели аппарата «Вега» (ВЕГА.py).

ЧТО СРАВНИВАЕТСЯ
  Эталон:  ВЕГА.py — плоское движение над невращающейся сферой, без ветра.
  Модель:  расширенная модель, приведённая к тем же условиям:
             * ветер выключен (WIND_ON = False -> wind=None),
             * вращение Венеры выключено (ROTATION_ON = False -> omega_planet = 0),
             * начальная скорость задана относительно поверхности (entry_frame = "relative"),
             * та же таблица атмосферы и то же g = 8,871 м/с² (HARMONIZE_INPUTS = True),
             * аэродинамика и циклограмма — из ВЕГА.py (vega_aero.py).
  При этих условиях 3D-уравнения расширенной модели переходят в плоские уравнения ВЕГА.py,
  так что расхождение показывает ошибки реализации (уравнения, системы координат,
  интегратор, переходы между этапами).

РЕЖИМЫ (MODE)
  "verify" — эталон (ВЕГА.py с классическим РК4) + расширенная 3-DOF и 6-DOF, таблицы,
             графики, проверка допусков;
  "wind"   — та же циклограмма «Веги» в расширенной 3-DOF с ветром и вращением планеты:
             снос от ветра для N_WIND реализаций (что даёт расширение модели сверх ВЕГА.py).

ЗАПУСК (Windows и macOS одинаково):
    python verify_vega.py              — графики на экран
    python verify_vega.py --no-show    — только файлы в папку «результаты»
"""

from __future__ import annotations

import logging
import math as m
import multiprocessing
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------
MODE = "verify"                 # "verify" или "wind"
WIND_ON = False                 # ветер в расширенной модели (для верификации — False)
ROTATION_ON = False             # вращение Венеры (для верификации — False)
HARMONIZE_INPUTS = True         # атмосфера и g как в ВЕГА.py
RUN_6DOF = True
CHECK_SPHERE = True             # доп. прогон 3-DOF не по экватору (проверка сферических членов)
SPHERE_LAT, SPHERE_AZ = 30.0, 45.0
N_WIND = 20                     # реализаций ветра в режиме "wind"
BASE_SEED = 2026
LATITUDE_DEG = 0.0
AZIMUTH_DEG = 90.0              # азимут входа; для плоской задачи без ветра не важен

# Допуски согласия с эталоном (классический РК4) на всём общем интервале времени
TOL = dict(H=0.005, V=0.01, L=0.005, TETTA_DEG=0.5)   # доли (H, V, L) и градусы (θ)
SWITCH_WINDOW = 1.0             # с, окрестность смены этапа, исключаемая из оценки допусков

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "результаты")

# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extended_runner as er                       # noqa: E402

if HARMONIZE_INPUTS:
    dc, d6 = er.harmonize_inputs(atmosphere="original")
else:
    import descent_core as dc                      # noqa: E402
    import descent_6dof as d6                      # noqa: E402
import vega_aero as va                             # noqa: E402
import vega_reference as vr                        # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def _setup_plot(show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _finish(plt, fig, name, show):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=150)
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Сравнение
# ---------------------------------------------------------------------------
def compare(ref, mod):
    """Отклонения модели от эталона на сетке времени эталона (общий интервал).
    Наибольшие отклонения считаются ВНЕ окрестности ±SWITCH_WINDOW с моментов смены этапов
    эталона: там скорость меняется скачком (раскрытие парашюта, сброс массы), и сдвиг момента
    переключения на один шаг даёт большое, но не относящееся к модели отклонение.
    Сами сдвиги моментов переключения выводятся отдельно (dt_switch)."""
    t_end = min(ref["T"][-1], mod["T"][-1])
    msk = ref["T"] <= t_end
    T = ref["T"][msk]
    res = {"T": T}
    for k in ("H", "V", "TETTA", "L"):
        res["d" + k] = np.interp(T, mod["T"], mod[k]) - ref[k][msk]
    sw = [e["t"] for e in ref["events"][:-1]]
    far = np.ones(T.size, bool)
    for ts in sw:
        far &= np.abs(T - ts) > SWITCH_WINDOW
    res["far"] = far
    Vr, Hr, Lr = ref["V"][msk], ref["H"][msk], ref["L"][msk]
    aH, aV, aL, aT = (np.abs(res[k])[far] for k in ("dH", "dV", "dL", "dTETTA"))
    res["max"] = dict(
        H_m=float(aH.max()), H_rel=float(aH.max() / Hr.max()),
        V_ms=float(aV.max()), V_rel=float(np.max(aV / Vr[far])),
        L_m=float(aL.max()), L_rel=float(aL.max() / max(Lr.max(), 1.0)),
        TETTA_deg=float(aT.max()),
        V_rel_all=float(np.max(np.abs(res["dV"]) / Vr)))
    res["dt_switch"] = [float(em["t"] - er_["t"]) for er_, em in zip(ref["events"][:-1], mod["events"][:-1])]
    return res


def check(c):
    mx = c["max"]
    return dict(H=mx["H_rel"] <= TOL["H"], V=mx["V_rel"] <= TOL["V"],
                L=mx["L_rel"] <= TOL["L"], TETTA=mx["TETTA_deg"] <= TOL["TETTA_DEG"])


def print_events(runs):
    print("\nКонтрольные точки (конец каждого этапа):")
    hdr = f"  {'модель':38s} {'t, с':>8s} {'H, км':>9s} {'V, м/с':>9s} {'θ, град':>8s} {'L, км':>9s} {'M':>6s}"
    for si, st in enumerate(va.STAGES):
        print(f" {st.name}")
        print(hdr)
        for r in runs:
            if si < len(r["events"]):
                e = r["events"][si]
                print(f"  {r['name']:38s} {float(e['t']):8.2f} {float(e['H']) / 1e3:9.3f} {float(e['V']):9.3f} "
                      f"{float(e['tetta']):8.3f} {float(e['L']) / 1e3:9.3f} {float(e['mach']):6.3f}")


def write_excel(runs, comps, path):
    try:
        from openpyxl import Workbook
    except ImportError:
        print("openpyxl не установлен — таблица Excel не записана (pip install openpyxl)")
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "Этапы"
    ws.append(["Этап", "Модель", "t, с", "H, м", "V, м/с", "θ, град", "L, м", "M"])
    for si, st in enumerate(va.STAGES):
        for r in runs:
            if si < len(r["events"]):
                e = r["events"][si]
                ws.append([st.name, r["name"]] + [float(e[k]) for k in ("t", "H", "V", "tetta", "L", "mach")])
    ws2 = wb.create_sheet("Отклонения")
    ws2.append(["Модель", "max|ΔH|, м", "max|ΔH|/Hmax", "max|ΔV|, м/с", "max|ΔV|/V", "max|ΔL|, м",
                "max|ΔL|/Lmax", "max|Δθ|, град", "Допуски выполнены", "Сдвиги смены этапов, с",
                "max|ΔV|/V с окрестностями смены"])
    for name, c in comps.items():
        mx, ok = c["max"], check(c)
        ws2.append([name, mx["H_m"], mx["H_rel"], mx["V_ms"], mx["V_rel"], mx["L_m"], mx["L_rel"],
                    mx["TETTA_deg"], "да" if all(ok.values()) else "нет",
                    "; ".join(f"{x:+.3f}" for x in c["dt_switch"]), mx["V_rel_all"]])
    ws3 = wb.create_sheet("Траектории")
    ref = runs[0]
    T = np.arange(0.0, ref["T"][-1], 1.0)
    head = ["t, с"]
    cols = [T]
    for r in runs:
        for k, lab in (("H", "H, м"), ("V", "V, м/с"), ("TETTA", "θ, град"), ("L", "L, м")):
            head.append(f"{r['name']}: {lab}")
            cols.append(np.interp(T, r["T"], r[k]))
    ws3.append(head)
    for row in zip(*cols):
        ws3.append([float(x) for x in row])
    wb.save(path)


# ---------------------------------------------------------------------------
def plot_verify(runs, comps, show):
    plt = _setup_plot(show)
    styles = ["k-", "r--", "c:", "g-."]
    panels = (("T", "H", 1e-3, "Время, с", "Высота, км"),
              ("T", "V", 1.0, "Время, с", "Скорость, м/с"),
              ("T", "TETTA", 1.0, "Время, с", "Траекторный угол, град"),
              ("L", "H", 1e-3, "Дальность, км", "Высота, км"),
              ("T", "napor", 1e-3, "Время, с", "Скоростной напор, кПа"),
              ("T", "nx", 1.0, "Время, с", "Перегрузка, g"))
    for tmax, suffix in ((None, "full"), (90.0, "stage1_3")):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
        for ax, (xk, yk, ys, xl, yl) in zip(axs.flat, panels):
            for r, sty in zip(runs, styles):
                sel = slice(None) if tmax is None else r["T"] <= tmax
                xs = r[xk][sel] / (1e3 if xk == "L" else 1.0)
                ax.plot(xs, r[yk][sel] * ys, sty, lw=1.2, label=r["name"])
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.grid(True)
        axs[0, 0].legend(fontsize=8)
        fig.suptitle("Верификация расширенной модели по модели «Веги»"
                     + ("" if tmax is None else f" (первые {tmax:.0f} с)"), fontsize=14)
        _finish(plt, fig, f"сравнение_{suffix}.png", show)

    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for (name, c), sty in zip(comps.items(), styles[1:]):
        for ax, k, lab in zip(axs.flat, ("dH", "dV", "dTETTA", "dL"),
                              ("ΔH, м", "ΔV, м/с", "Δθ, град", "ΔL, м")):
            ax.plot(c["T"], c[k], sty, lw=1.0, label=name)
            ax.set_ylabel(lab)
            ax.grid(True)
    for ax in axs[1]:
        ax.set_xlabel("Время, с")
        ax.set_xscale("symlog", linthresh=100)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Отклонения расширенной модели от эталона (ВЕГА.py): модель минус эталон", fontsize=14)
    _finish(plt, fig, "отклонения.png", show)


def mode_verify(show):
    t0 = time.time()
    print("Расчёт эталона ВЕГА.py (классический РК4)...", flush=True)
    ref_c = vr.run_reference("classic")
    wind = None
    if WIND_ON:
        from venus_wind import VenusWindModel
        wind = VenusWindModel(latitude_deg=LATITUDE_DEG).sample(np.random.default_rng(BASE_SEED))
    omega = dc.OMEGA_VENUS if ROTATION_ON else 0.0
    kw = dict(wind=wind, omega_planet=omega, lat0_deg=LATITUDE_DEG, azimuth_deg=AZIMUTH_DEG)
    print("Расчёт расширенной модели 3-DOF...", flush=True)
    m3 = er.run_3dof(**kw)
    runs = [ref_c, m3]
    if CHECK_SPHERE and not (WIND_ON or ROTATION_ON):
        # тот же спуск по большому кругу, но не по экватору и не на восток: работают члены
        # с tgφ и 1/(r·cosφ); L, H, V, θ должны совпасть, боковое отклонение Z — остаться 0
        print(f"Расчёт расширенной модели 3-DOF (φ0 = {SPHERE_LAT}°, ψ0 = {SPHERE_AZ}°)...", flush=True)
        m3s = er.run_3dof(lat0_deg=SPHERE_LAT, azimuth_deg=SPHERE_AZ)
        m3s["name"] = f"Расширенная 3-DOF, φ0={SPHERE_LAT:.0f}°, ψ0={SPHERE_AZ:.0f}°"
        runs.append(m3s)
    if RUN_6DOF:
        print("Расчёт расширенной модели 6-DOF...", flush=True)
        runs.append(er.run_6dof(**kw))
    print(f"Время расчёта: {time.time() - t0:.1f} с")

    if not any(r["landed"] for r in runs):
        print(f"\nПримечание: по циклограмме ВЕГА.py расчёт заканчивается при t = 3000 с, "
              f"на высоте {ref_c['H'][-1] / 1e3:.1f} км (до поверхности аппарат не доходит).")
    print_events(runs)

    comps = {}
    for r in runs[1:]:
        comps[r["name"]] = compare(ref_c, r)
    print(f"\nНаибольшие отклонения от эталона (ВЕГА.py, классический РК4) вне ±{SWITCH_WINDOW:g} с от смены этапов:")
    print(f"  {'модель':38s} {'|ΔH|, м':>9s} {'|ΔV|, м/с':>10s} {'|ΔV|/V':>8s} {'|ΔL|, м':>9s} {'|Δθ|, град':>10s}  допуски")
    for name, c in comps.items():
        mx, ok = c["max"], check(c)
        flag = "выполнены" if all(ok.values()) else "НЕ выполнены: " + ", ".join(k for k, v in ok.items() if not v)
        print(f"  {name:38s} {mx['H_m']:9.2e} {mx['V_ms']:10.2e} {mx['V_rel']:8.2%} {mx['L_m']:9.2e} "
              f"{mx['TETTA_deg']:10.2e}  {flag}")
    print(f"\nСдвиг моментов смены этапов относительно эталона, с, и max|ΔV|/V с учётом окрестностей смены:")
    for name, c in comps.items():
        print(f"  {name:38s} " + "  ".join(f"{x:+.3f}" for x in c["dt_switch"])
              + f"   |ΔV|/V = {c['max']['V_rel_all']:.2%}")
    for r in runs[1:]:
        if "Z" in r:
            print(f"  {r['name']}: max|Z| = {np.abs(r['Z']).max():.3e} м (должно быть ≈ 0)")
    print(f"  Допуски: |ΔH| ≤ {TOL['H']:.1%}·Hmax, |ΔV| ≤ {TOL['V']:.0%}·V, |ΔL| ≤ {TOL['L']:.1%}·Lmax, "
          f"|Δθ| ≤ {TOL['TETTA_DEG']}°")
    if WIND_ON or ROTATION_ON:
        print("\nВНИМАНИЕ: включены ветер и/или вращение планеты — это уже не верификация, "
              "отклонения содержат физический эффект, а не только ошибку реализации.")

    os.makedirs(OUT_DIR, exist_ok=True)
    write_excel(runs, comps, os.path.join(OUT_DIR, "верификация_Вега.xlsx"))
    plot_verify(runs, comps, show)
    print(f"\nРезультаты: {OUT_DIR}")


# ---------------------------------------------------------------------------
def _wind_task(seed):
    from venus_wind import VenusWindModel
    wm = VenusWindModel(latitude_deg=LATITUDE_DEG)
    wind = wm.sample(np.random.default_rng(seed))
    r = er.run_3dof(wind=wind, omega_planet=dc.OMEGA_VENUS if ROTATION_ON else 0.0,
                    lat0_deg=LATITUDE_DEG, azimuth_deg=AZIMUTH_DEG)
    return {k: r[k] for k in ("T", "H", "L", "Z", "events")}


def mode_wind(show):
    seeds = np.random.SeedSequence(BASE_SEED).spawn(N_WIND)
    t0 = time.time()
    calm = er.run_3dof(omega_planet=dc.OMEGA_VENUS if ROTATION_ON else 0.0,
                       lat0_deg=LATITUDE_DEG, azimuth_deg=AZIMUTH_DEG)
    with multiprocessing.Pool() as pool:
        res = pool.map(_wind_task, seeds)
    print(f"Время расчёта: {time.time() - t0:.1f} с")
    Lc, Zc = calm["L"][-1], calm["Z"][-1]
    dL = np.array([r["L"][-1] - Lc for r in res])
    dZ = np.array([r["Z"][-1] - Zc for r in res])
    print(f"Снос ветром в конце расчёта (t = {calm['T'][-1]:.0f} с, H ≈ {calm['H'][-1] / 1e3:.1f} км), "
          f"{N_WIND} реализаций:")
    print(f"  по дальности: M = {dL.mean() / 1e3:8.2f} км, σ = {dL.std(ddof=1) / 1e3:6.2f} км")
    print(f"  боковой:      M = {dZ.mean() / 1e3:8.2f} км, σ = {dZ.std(ddof=1) / 1e3:6.2f} км")
    os.makedirs(OUT_DIR, exist_ok=True)
    plt = _setup_plot(show)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for r in res:
        ax[0].plot((r["L"] - np.interp(r["T"], calm["T"], calm["L"])) / 1e3, r["H"] / 1e3, lw=0.7)
        ax[1].plot(r["L"] / 1e3, r["Z"] / 1e3, lw=0.7)
    ax[0].set_xlabel("Снос по дальности относительно расчёта без ветра, км")
    ax[0].set_ylabel("Высота, км")
    ax[1].plot(calm["L"] / 1e3, calm["Z"] / 1e3, "k", lw=2, label="без ветра")
    ax[1].set_xlabel("Дальность L, км")
    ax[1].set_ylabel("Боковое отклонение Z, км")
    ax[1].legend()
    for a in ax:
        a.grid(True)
    fig.suptitle("Циклограмма «Веги» в расширенной модели с ветром", fontsize=14)
    _finish(plt, fig, "снос_ветром.png", show)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    show = "--no-show" not in sys.argv
    {"verify": mode_verify, "wind": mode_wind}[MODE](show)
