"""
extended_runner.py — прогон РАСШИРЕННОЙ модели пенетратора по циклограмме «Веги».

Используются функции расширенной модели без изменений:
  3-DOF: descent_core.rhs + descent_core.rk4_step (сферическая вращающаяся планета, ENU,
         ветер через воздушную скорость);
  6-DOF: descent_6dof.rhs6 + descent_6dof.rk4 (инерциальная система, кватернион,
         уравнения Эйлера, переменный шаг).
Меняются только параметры аппарата на каждом этапе (масса, S, Cx), поэтому здесь свой
цикл по этапам вместо simulate()/simulate6(), которые рассчитаны на один аппарат.

ВАЖНО: функция harmonize_inputs() должна вызываться ДО первого импорта descent_6dof,
потому что descent_6dof при импорте заранее табулирует плотность.
"""

from __future__ import annotations

import math as m

import numpy as np

import vega_aero as va

_HARMONIZED = None


def harmonize_inputs(atmosphere: str = "original", g: float | None = va.G_VEGA):
    """Делает исходные данные расширенной модели такими же, как в ВЕГА.py.
    atmosphere = "original" — таблица плотности ВЕГА.py (без исправления 102…118 км);
                 "fixed"    — исправленная таблица descent_core (FIX_RHO_100_120).
    g — ускорение свободного падения у поверхности (None — оставить 8,87 из descent_core)."""
    global _HARMONIZED
    import descent_core as dc
    import sys
    if "descent_6dof" in sys.modules and _HARMONIZED != (atmosphere, g):
        raise RuntimeError("harmonize_inputs() нужно вызвать до импорта descent_6dof")
    if atmosphere == "original":
        dc.RO_TAB = list(dc.RO_TAB_ORIG)
    elif atmosphere == "fixed":
        dc.RO_TAB = dc._fix_rho(dc.H_TAB, dc.RO_TAB_ORIG)
    else:
        raise ValueError(atmosphere)
    if g is not None:
        dc.g0 = g
    _HARMONIZED = (atmosphere, g)
    import descent_6dof as d6
    d6.MU = dc.g0 * dc.Rb * dc.Rb
    return dc, d6


# ---------------------------------------------------------------------------
# 3-DOF
# ---------------------------------------------------------------------------
def run_3dof(stages=va.STAGES, wind=None, omega_planet: float = 0.0, entry_frame: str = "relative",
             lat0_deg: float = 0.0, lon0_deg: float = 0.0, azimuth_deg: float = 90.0,
             h0: float = va.H0, V0: float = va.V0, tetta0_deg: float = va.TETTA0_DEG, dt: float = va.DT):
    import descent_core as dc
    lat0, lon0, psi0, th0 = (x * dc.cToRad for x in (lat0_deg, lon0_deg, azimuth_deg, tetta0_deg))
    ct = m.cos(th0)
    VE = V0 * ct * m.sin(psi0)
    if entry_frame == "inertial":
        VE -= omega_planet * (dc.Rb + h0) * m.cos(lat0)
    s = (VE, V0 * ct * m.cos(psi0), V0 * m.sin(th0), lat0, lon0, dc.Rb + h0)
    t = 0.0
    keys = ("T", "H", "V", "Va", "TETTA", "PSI", "lat", "lon", "napor", "nx", "MAH", "CX", "stage")
    rec = {k: [] for k in keys}

    def state_values(s, t, si, st):
        VE, VN, VU, phi, lam, r = s
        h = r - dc.Rb
        u, v, w = dc.wind_enu(wind, h)
        Va = m.sqrt((VE - u) ** 2 + (VN - v) ** 2 + (VU - w) ** 2)
        V, th, psi = dc.flight_angles(VE, VN, VU)
        ro = dc.Get_ro(h)
        mach = Va / dc.v_sound(h)
        q = 0.5 * ro * Va * Va
        gR = dc.gravy_const * dc.mass_planet / r ** 2
        cx = st.cx_eff(mach, Va)
        return h, Va, ro, mach, (t, h, V, Va, th * dc.cToDeg, psi * dc.cToDeg, phi, lam, q,
                                 q * cx * st.S / (st.mass * gR), mach, cx, si)

    def record(vals):
        for k, v in zip(keys, vals):
            rec[k].append(v)

    record(state_values(s, t, 0, stages[0])[-1])
    events = []
    landed = False
    for si, st in enumerate(stages):
        while True:
            h, Va, ro, mach, _ = state_values(s, t, si, st)
            if st.end_kind == "mach" and not mach > st.end_value:
                break
            if st.end_kind == "time" and not t <= st.end_value:
                break
            cx = st.cx_eff(mach, Va)
            s_prev, t_prev = s, t
            s = dc.rk4_step(s, dt, ro, cx, st.S, st.mass, wind, omega_planet)
            t += dt
            if s[5] < dc.Rb:
                f = (s_prev[5] - dc.Rb) / (s_prev[5] - s[5])
                s = tuple(a + f * (b - a) for a, b in zip(s_prev, s))
                t = t_prev + f * dt
                landed = True
            record(state_values(s, t, si, st)[-1])
            if landed:
                break
        _, _, _, mach, vals = state_values(s, t, si, st)
        events.append(dict(stage=st.name, t=t, H=vals[1], V=vals[2], tetta=vals[4], mach=mach))
        if landed:
            break
    out = {k: np.asarray(v) for k, v in rec.items()}
    frame = dc.track_frame(lat0, lon0, psi0)
    out["L"], out["Z"] = dc.downrange_crossrange(out["lat"], out["lon"], frame)
    for ev, i in zip(events, _event_indices(out["T"], events)):
        ev["L"], ev["Z"] = float(out["L"][i]), float(out["Z"][i])
    out["events"], out["landed"] = events, landed
    out["name"] = "Расширенная 3-DOF" + (" + ветер" if wind is not None else "")
    return out


def _event_indices(T, events):
    return [int(np.argmin(np.abs(T - ev["t"]))) for ev in events]


# ---------------------------------------------------------------------------
# 6-DOF
# ---------------------------------------------------------------------------
# «Вега» — сферический спускаемый аппарат: сила сопротивления сферы направлена против
# воздушной скорости при любой ориентации. В descent_6dof это получается при
# C_Nα = C_A, т.е. cone_half_angle_deg = 45° (ctg²45° = 1). Тогда поступательное движение
# не зависит от углового, и 6-DOF должна дать то же, что 3-DOF и эталон: проверяются
# интегрирование в инерциальной системе, пересчёт ENU, кватернион и переменный шаг.
# Моменты инерции — сплошной шар Ø2,4 м массой этапа (данных по угловому движению «Веги» нет,
# на траекторию при C_Nα = C_A они не влияют).
def body_for_stage(st, x_st=0.05):
    import descent_6dof as d6
    d = m.sqrt(4.0 * st.S / m.pi)
    I = 0.4 * st.mass * (1.2 ** 2)
    return d6.Body(mass=st.mass, d_ref=d, Ix=0.9 * I, It=I, x_st=x_st, y_cm=0.0,
                   cone_half_angle_deg=45.0, cmq=-0.5, clp=0.0)


def run_6dof(stages=va.STAGES, wind=None, omega_planet: float = 0.0, entry_frame: str = "relative",
             lat0_deg: float = 0.0, lon0_deg: float = 0.0, azimuth_deg: float = 90.0,
             h0: float = va.H0, V0: float = va.V0, tetta0_deg: float = va.TETTA0_DEG,
             dt_max: float = 0.05, step_k: float = 0.1, save_dt: float = 0.1, dt_mach: float = va.DT):
    import descent_core as dc
    import descent_6dof as d6
    p = d6.Params6(V0=V0, tetta0=tetta0_deg * dc.cToRad, azimuth=azimuth_deg * dc.cToRad,
                   lat0=lat0_deg * dc.cToRad, lon0=lon0_deg * dc.cToRad, h0=h0,
                   entry_frame=entry_frame, omega_planet=omega_planet, spin0=0.0,
                   dt_max=dt_max, step_k=step_k, save_dt=save_dt)
    s = d6.initial_state(p)
    t = 0.0
    rec = {k: [] for k in d6.REC_KEYS}
    stage_rec = []
    events = []
    landed = False

    for si, st in enumerate(stages):
        body = body_for_stage(st)

        def cx(Mach, h, st=st):
            _, a = d6.atmosphere(h)
            return st.cx_eff(Mach, Mach * a)

        t_next = t
        while True:
            o = {}
            d6.rhs6(t, s, body, cx, wind, omega_planet, o)
            if st.end_kind == "mach" and not o["Mach"] > st.end_value:
                break
            if st.end_kind == "time" and not t <= st.end_value:
                break
            if t >= t_next - 1e-12:
                d6._record(rec, t, s, p, body, cx, wind)
                stage_rec.append(si)
                t_next = t + save_dt
            w_char = max(m.sqrt(s[10] ** 2 + s[11] ** 2 + s[12] ** 2), o["omega_n"], o["k_drag"], 1e-3)
            dt = min(p.dt_max, max(p.dt_min, p.step_k / w_char))
            if st.end_kind == "mach":            # смена этапа по M: шаг не крупнее шага эталона,
                dt = min(dt, dt_mach)            #  иначе момент раскрытия парашюта запаздывает
            if st.end_kind == "time" and t + dt > st.end_value:   # точно попасть в момент смены этапа
                dt = max(st.end_value - t + 1e-9, 1e-6)
            s_prev, t_prev = s, t
            s = d6.rk4(t, s, dt, body, cx, wind, omega_planet)
            t += dt
            r = m.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2)
            if r < dc.Rb:
                r_prev = m.sqrt(s_prev[0] ** 2 + s_prev[1] ** 2 + s_prev[2] ** 2)
                f = (r_prev - dc.Rb) / (r_prev - r)
                s = tuple(a + f * (b - a) for a, b in zip(s_prev, s))
                t = t_prev + f * dt
                landed = True
                break
        d6._record(rec, t, s, p, body, cx, wind)
        stage_rec.append(si)
        events.append(dict(stage=st.name, t=t, H=rec["H"][-1], V=rec["V"][-1], tetta=rec["TETTA"][-1],
                           mach=rec["MAH"][-1]))
        if landed:
            break

    out = {k: np.asarray(v) for k, v in rec.items()}
    out["stage"] = np.asarray(stage_rec)
    frame = dc.track_frame(p.lat0, p.lon0, p.azimuth)
    out["L"], out["Z"] = dc.downrange_crossrange(out["lat"], out["lon"], frame)
    for ev, i in zip(events, _event_indices(out["T"], events)):
        ev["L"], ev["Z"] = float(out["L"][i]), float(out["Z"][i])
    out["events"], out["landed"] = events, landed
    out["name"] = "Расширенная 6-DOF" + (" + ветер" if wind is not None else "")
    return out
