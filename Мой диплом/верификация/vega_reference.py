"""
vega_reference.py — эталон: упрощённая плоская модель из ВЕГА.py, оформленная функцией.

Уравнения, атмосфера, Cx, циклограмма и порядок вычислений — те же, что в ВЕГА.py:
    dV/dt     = −g(R)·sinθ − [½ρV²(Cxa·S + Cn·Fn) + T_mrla] / m
    dθ/dt     = −cosθ·(g(R)/V − V/R)
    dL/dt     = V·Rb/R·cosθ
    dR/dt     = V·sinθ
ρ, a, Cxa фиксируются на шаге; шаг 0,01 с.

rk4_mode:
  "original" — интегратор runge_kutta_4 из ВЕГА.py без изменений по смыслу. В нём на
               промежуточных стадиях к самой переменной прибавляется ещё dt/2 (dt),
               строка derivatives_1[dx[i]] += dt / 2: dx = ['V', 'L', 'tetta', 'R'] —
               это сами переменные, а не независимая переменная t. Кроме того, dL_func
               берёт R из глобальной переменной (значение на начало шага).
  "classic"  — классический Рунге–Кутта 4-го порядка с теми же правыми частями.
Сравнение двух режимов показывает, сколько в расхождении моделей вносит сам эталон.
"""

from __future__ import annotations

import math as m

import numpy as np

import vega_aero as va
from descent_core import Rb, gravy_const, mass_planet


def run_reference(rk4_mode: str = "original", stages=va.STAGES, dt: float = va.DT,
                  h0: float = va.H0, V0: float = va.V0, tetta0_deg: float = va.TETTA0_DEG,
                  get_ro=None, v_sound=None, g: float = va.G_VEGA, stop_at_ground: bool = True):
    """Возвращает словарь numpy-массивов (точки ПОСЛЕ каждого шага, плюс начальная точка)
    и список событий смены этапов."""
    import descent_core as dc
    get_ro = get_ro or dc.Get_ro
    v_sound = v_sound or dc.v_sound
    if rk4_mode not in ("original", "classic"):
        raise ValueError(rk4_mode)

    V, L, tetta, R, t = float(V0), 0.0, tetta0_deg * m.pi / 180.0, Rb + h0, 0.0

    def derivs(Vv, tt, RR, R_for_L, ro, area, mass, T):
        gR = g * Rb ** 2 / RR ** 2
        dV = (-mass * gR * m.sin(tt) - 0.5 * ro * Vv ** 2 * area - T) / mass
        dL = Vv * Rb / R_for_L * m.cos(tt)
        dth = -(m.cos(tt) * (gR / Vv - Vv / RR))
        dR = Vv * m.sin(tt)
        return dV, dL, dth, dR

    def step_original(ro, area, mass, T):
        # точная копия логики runge_kutta_4 из ВЕГА.py
        R_glob = R
        init = dict(V=V, L=L, tetta=tetta, R=R)
        keys = ("V", "L", "tetta", "R")

        def f(st):
            return derivs(st["V"], st["tetta"], st["R"], R_glob, ro, area, mass, T)

        k1 = f(init)
        d1 = {k: init[k] + k1[i] * dt / 2 + dt / 2 for i, k in enumerate(keys)}
        k2 = f(d1)
        d2 = {k: init[k] + k2[i] * dt / 2 + dt / 2 for i, k in enumerate(keys)}
        k3 = f(d2)
        d3 = {k: init[k] + k3[i] * dt + dt for i, k in enumerate(keys)}
        k4 = f(d3)
        return tuple(init[k] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i, k in enumerate(keys))

    def step_classic(ro, area, mass, T):
        s0 = (V, L, tetta, R)

        def f(s):
            return derivs(s[0], s[2], s[3], s[3], ro, area, mass, T)

        k1 = f(s0)
        k2 = f(tuple(a + 0.5 * dt * b for a, b in zip(s0, k1)))
        k3 = f(tuple(a + 0.5 * dt * b for a, b in zip(s0, k2)))
        k4 = f(tuple(a + dt * b for a, b in zip(s0, k3)))
        return tuple(a + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(s0, k1, k2, k3, k4))

    step = step_original if rk4_mode == "original" else step_classic
    rec = {k: [] for k in ("T", "H", "V", "TETTA", "L", "napor", "nx", "MAH", "CX", "stage")}

    def record(stage_idx, st):
        h = R - Rb
        ro = get_ro(h)
        a = v_sound(h)
        mach = V / a
        gR = gravy_const * mass_planet / R ** 2
        q = 0.5 * ro * V * V
        X = q * st.drag_area(mach) + st.T_coef * ro
        for k, v in zip(rec, (t, h, V, tetta * 180 / m.pi, L, q, X / (st.mass * gR), mach,
                              st.cx_eff(mach, V), stage_idx)):
            rec[k].append(v)

    events = []
    record(0, stages[0])
    mach = V / v_sound(R - Rb)
    landed = False
    for si, st in enumerate(stages):
        if si > 0:
            mach = V / v_sound(R - Rb)       # как в ВЕГА.py: пересчёт после этапа
        while (mach > st.end_value) if st.end_kind == "mach" else (t <= st.end_value):
            a = v_sound(R - Rb)
            ro = get_ro(R - Rb)
            mach_step = V / a
            area = st.drag_area(mach_step)
            T = st.T_coef * ro
            R_prev = R
            prev = (t, V, L, tetta, R)
            V, L, tetta, R = step(ro, area, st.mass, T)
            t += dt
            mach = V / a                     # в ВЕГА.py: новая V, скорость звука — с начала шага
            if stop_at_ground and R < Rb:
                f = (R_prev - Rb) / (R_prev - R)
                t, V, L, tetta, R = (p_ + f * (n_ - p_) for p_, n_ in zip(prev, (t, V, L, tetta, R)))
                record(si, st)
                landed = True
                break
            record(si, st)
        events.append(dict(stage=st.name, t=t, H=R - Rb, V=V, tetta=tetta * 180 / m.pi, L=L,
                           mach=V / v_sound(R - Rb)))
        if landed:
            break
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["events"] = events
    out["landed"] = landed
    out["name"] = f"ВЕГА.py ({'исходный РК4' if rk4_mode == 'original' else 'классический РК4'})"
    return out
