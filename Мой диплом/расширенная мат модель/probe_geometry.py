"""
probe_geometry.py — явное задание геометрии зонда-пенетратора и расчёт по ней
аэродинамических и массово-инерционных характеристик для descent_6dof.Body.

КАК ЗАДАЁТСЯ ГЕОМЕТРИЯ
----------------------
Наружный профиль — осесимметричное тело из участков (Section), перечисленных
ОТ КОРМЫ К НОСКУ, как на чертеже (слева направо). Каждый участок — усечённый конус
или цилиндр: длина по оси и диаметры на кормовом и носовом торцах, мм.
    Section(L_мм, D_корма_мм, D_нос_мм, name=..., fill="solid"|"shell", mass=кг|None)
Если диаметр соседних участков не совпадает, между ними автоматически появляется
плоский уступ (кольцевой торец). Носок с D_нос = 0 — острый; D_нос > 0 — плоский торец.
Удобные конструкторы: cylinder(L, D), cone_by_angle(D_корма, D_нос, полный_угол).

Внутри всё пересчитывается в оси с началом в вершине носка, x — к корме, м.

ЧТО СЧИТАЕТСЯ
-------------
Характерные величины: d_ref = максимальный диаметр, S_ref = π d_ref²/4, длина,
объём, площадь боковой поверхности.

Осевая сила C_A(M) (на S_ref). Модель выбирается полем cx_model:
  "smooth" (по умолчанию) — гладкая зависимость, см. cp_element_smooth();
  "legacy" — давление по прежней формуле Cx_cone (скачки при M = 1,2 и M = 5);
  "table"  — своя таблица cx_table = (M, Cx), линейная интерполяция.
Для "smooth" и "legacy" C_A — сумма вкладов:
  * давление на каждый участок, обращённый к потоку (расширяющийся к корме конус,
    носовой конус, передний уступ, плоский носок): C_p,i(M, δ_i) · ΔA_i / S_ref,
    где δ_i — местный угол наклона поверхности к оси (уступ — 90°), ΔA_i — прирост
    площади сечения на участке. C_p,i = cp_element_smooth(M, δ_i) — одна формула для
    любого угла: пологие элементы (δ ≤ 15°) — острый конус (эмпирика Флимана, пик около
    M = 1), крутые (δ ≥ 45°, уступы, торцы) — форма вашей эталонной кривой тупого конуса
    (пик около M = 2,2, плато на гиперзвуке K_HYP·sin²δ), между ними — плавное смешение.
    Поэтому при изменении геометрии Cx(M) пересчитывается сам, без таблиц.
    cx_model="legacy" — прежняя формула Cx_cone;
  * трение: C_f(M) · S_бок / S_ref, C_f = 0,074/Re^0,2 при Re = 1e6 (как в Cx_cone),
    на сверхзвуке с поправкой на сжимаемость (1 + 0,144 M²)^−0,65;
  * донное сопротивление на кормовом торце и задних уступах:
    C_дон = 0,12 + 0,13 M² (M < 1), C_дон = min(0,25/M, 1,43/M²) (M ≥ 1).
    Отключается base_drag=False.

Нормальная сила (на рад, на S_ref) — ньютоновская / тонкого тела оценка по участкам:
    C_Nα,i = 2 cos²δ_i · ΔA_i / S_ref,
приложена в центре прироста площади участка x_i = ∫x dA / ΔA. Для острого конуса это
2cos²θ — то же, что прежнее C_Nα/C_A = ctg²θ при C_A = 2 sin²θ. Сужающиеся к корме
участки и уступы нормальной силы не дают (затенены / отрыв).
    x_цд = Σ C_Nα,i x_i / Σ C_Nα,i,    x_st = x_цд − x_цм  (> 0 — статически устойчив).

Демпфирование тангажа (квазистационарная оценка по тем же участкам):
    C_mq = −2 Σ C_Nα,i ((x_i − x_цм)/d_ref)².

Масса и моменты инерции: тело режется на тонкие слои по x. Участок fill="solid" —
сплошное тело постоянной плотности, fill="shell" — тонкая оболочка (масса по боковой
поверхности, например металлическая юбка). Масса участка задаётся явно (mass=…);
участкам без массы остаток (total_mass − Σ заданных − точечные массы) распределяется
пропорционально объёму. Можно добавить точечные массы приборов на оси:
point_masses=[(x_от_носка_м, кг), ...]. Результат: x_цм, Ix, It (относительно ЦМ).

Всё на чистом Python + numpy, работает одинаково на Windows и macOS.
"""

from __future__ import annotations

import math as m
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Описание профиля
# ---------------------------------------------------------------------------
@dataclass
class Section:
    length_mm: float            # длина участка по оси, мм
    d_aft_mm: float             # диаметр на кормовом торце участка, мм
    d_fore_mm: float            # диаметр на носовом торце участка, мм
    name: str = ""
    fill: str = "solid"         # "solid" — сплошной, "shell" — тонкая оболочка
    mass: float | None = None   # кг; None — доля остатка пропорционально объёму

    def __post_init__(self):
        if self.length_mm <= 0 or self.d_aft_mm < 0 or self.d_fore_mm < 0:
            raise ValueError(f"Участок {self.name!r}: длина > 0, диаметры ≥ 0.")
        if self.fill not in ("solid", "shell"):
            raise ValueError(f"Участок {self.name!r}: fill должен быть 'solid' или 'shell'.")


def cylinder(length_mm, d_mm, **kw):
    return Section(length_mm, d_mm, d_mm, **kw)


def cone_by_angle(d_aft_mm, d_fore_mm, full_angle_deg, **kw):
    """Усечённый (или острый, d_fore = 0) конус с заданным ПОЛНЫМ углом раствора."""
    L = abs(d_aft_mm - d_fore_mm) / 2 / m.tan(m.radians(full_angle_deg / 2))
    return Section(L, d_aft_mm, d_fore_mm, **kw)


# ---------------------------------------------------------------------------
# Давление на элемент: ваша формула Cx_cone без члена трения
# ---------------------------------------------------------------------------
def cp_element(M, delta):
    """Коэффициент давления на наклонный (угол δ к оси) элемент, отнесённый к его
    площади в проекции на мидель. Совпадает с Cx_cone по давлению."""
    s2 = m.sin(delta) ** 2
    if M < 0.8:
        return min(0.8 * s2 * (0.7 + 0.3 * (M / 0.8)), 1.0)
    elif M < 1.2:
        sub = 0.8 * s2
        sup = 2.0 * s2 / m.sqrt(M ** 2 - 0.5)
        t = (M - 0.8) / 0.4
        peak = 1.0 + 2.0 * m.sin(m.pi * (M - 0.9) / 0.2) ** 2
        return min(sub + (sup - sub) * t * peak, 2.5)
    elif M < 5.0:
        return min(2.0 * s2 / m.sqrt(M ** 2 - 1) * m.sin(delta), 1.5)
    else:
        return min(2.0 * s2 * (1.0 + 0.5 / (1.4 * M ** 2 * s2)), 2.0)


# ---------------------------------------------------------------------------
# Гладкая модель давления (по умолчанию, cx_model="smooth")
# ---------------------------------------------------------------------------
M_CRIT = 0.8                # начало волнового кризиса для пологих элементов

# Эталон для тупых элементов: ваша кривая Cx(M) тупого конуса (плато 1,52 на гиперзвуке).
# На гиперзвуке C_p тупого элемента = K_HYP·sin²δ (ньютоновская форма), K_HYP подобран так,
# что эталонный конус даёт 1,52. При 60,6° это K_HYP ≈ 2 — классическая теория Ньютона.
# Если эталонная кривая относится к другому полууглу, поменяйте REF_HALF_ANGLE_DEG.
REF_HALF_ANGLE_DEG = 60.6
REF_CX_HYP = 1.52
K_HYP = REF_CX_HYP / m.sin(m.radians(REF_HALF_ANGLE_DEG)) ** 2

# Форма кривой Φ(M) = C_p(M)/C_p,гиперзвук для тупого элемента. Коэффициенты подобраны
# методом наименьших квадратов так, чтобы эталонный конус ВМЕСТЕ с донным сопротивлением
# и трением повторял вашу таблицу (отклонение ≤ 0,06, см. geometry_check/cx_comparison.png).
#   Φ = c0 + (1 − c0)·R − E·R·exp(−M/Me) + A·exp(−(ln(M/Mp)/s)²),   R = 1 − exp(−(M/m1)^p)
#   c0 — доля при M = 0; R — рост на дозвуке; A, Mp, s — пик (Mp ≈ 2,24), s — ширина
#   слева (s1) и справа (s2) от пика; E, Me — плавный выход на плато.
PHI_C0, PHI_M1, PHI_P = 0.4229, 0.6006, 1.2754
PHI_A, PHI_MP, PHI_S1, PHI_S2 = 0.1793, 2.2393, 0.1914, 0.4223
PHI_E, PHI_ME = 0.1339, 3.8829

# Пологие и крутые элементы: при δ ≤ 15° — модель острого конуса (пик около M = 1,
# спад по 1/M²), при δ ≥ 45° — модель тупого тела (пик около M = 2,2), между ними —
# плавное смешение. Так форма кривой сама меняется вместе с углами профиля.
SLENDER_DEG, BLUNT_DEG = 15.0, 45.0


def _smooth01(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def phi_blunt(M):
    """Форма Cx(M)/Cx_гиперзвук тупого элемента (→ 1 при M → ∞)."""
    R = 1.0 - m.exp(-(M / PHI_M1) ** PHI_P) if M > 0 else 0.0
    L = m.log(max(M, 1e-6) / PHI_MP)
    s = PHI_S1 if L < 0 else PHI_S2
    return (PHI_C0 + (1 - PHI_C0) * R - PHI_E * R * m.exp(-M / PHI_ME)
            + PHI_A * m.exp(-(L / s) ** 2))


def cp_blunt(M, delta):
    return K_HYP * m.sin(delta) ** 2 * phi_blunt(M)


def cp_slender(M, delta):
    """Волновое сопротивление острого конуса / наклонного элемента (эмпирика Флимана,
    Tactical Missile Design): (1,59 + 1,83/M²)·δ^1,69, δ в рад, M ≥ 1; на M = 0,8…1 —
    плавный рост от нуля, ниже M_CRIT волнового сопротивления нет."""
    if M >= 1.0:
        return (1.59 + 1.83 / (M * M)) * delta ** 1.69
    return 3.42 * delta ** 1.69 * _smooth01((M - M_CRIT) / (1.0 - M_CRIT))


def cp_element_smooth(M, delta):
    """C_p элемента (на площадь его проекции на мидель) как функция M и угла δ."""
    w = _smooth01((m.degrees(delta) - SLENDER_DEG) / (BLUNT_DEG - SLENDER_DEG))
    if w <= 0.0:
        return cp_slender(M, delta)
    if w >= 1.0:
        return cp_blunt(M, delta)
    return (1 - w) * cp_slender(M, delta) + w * cp_blunt(M, delta)


CORNER_SEP_DEG = 15.0       # излом контура круче — поток срывается на изломе
SMOOTH_SEP_DEG = 30.0       # на плавной кормовой поверхности срыв при таком наклоне к оси
                            #  (турбулентный срыв на сфере ≈ 110–120° от точки торможения)


def cp_boattail(M, beta):
    """Сопротивление разрежения на безотрывном сужающемся участке (на площадь проекции).
    Дозвук — давление почти восстанавливается, 0; сверхзвук — волна разрежения
    2β/√(M²−1), не больше вакуумного предела 2/(γM²); на M = 0,9…1,2 плавный рост."""
    vac = 2.0 / (1.3 * M * M) if M > 0 else 0.0
    if M >= 1.2:
        return min(2 * beta / m.sqrt(M * M - 1), vac)
    w = _smooth01((M - 0.9) / 0.3)
    return w * min(2 * beta / m.sqrt(1.2 ** 2 - 1), 2.0 / (1.3 * 1.44))


def spherical_cap(d_base_mm, height_mm, n=24, name="кормовой обтекатель", fill="shell", mass=None):
    """Сферический сегмент на корме: основание Ø d_base, высота h (h = d/2 — полусфера).
    Возвращает список участков ОТ КОРМЫ К НОСКУ (вершина сегмента первой) — вставляйте
    в начало списка профиля. Масса оболочки делится по участкам пропорционально площади."""
    R = d_base_mm / 2
    h = height_mm
    if not 0 < h <= R:
        raise ValueError("Высота сферического сегмента должна быть в пределах (0, d/2].")
    rho = (R * R + h * h) / (2 * h)                   # радиус сферы
    xs = np.linspace(0.0, h, n + 1)                    # от основания (0) к вершине (h)
    rs = np.sqrt(np.maximum(rho * rho - (rho - h + xs) ** 2, 0.0))
    rs[0], rs[-1] = R, 0.0
    areas = [m.pi * (rs[i] + rs[i + 1]) * m.hypot(xs[i + 1] - xs[i], rs[i] - rs[i + 1]) for i in range(n)]
    secs = []
    for i in range(n):                                 # i = 0 — у основания
        mi = None if mass is None else mass * areas[i] / sum(areas)
        secs.append(Section(xs[i + 1] - xs[i], 2 * rs[i + 1], 2 * rs[i], name=name, fill=fill, mass=mi))
    return secs[::-1]                                  # от кормы к носку


def cf_skin(M):
    cf = 0.074 / 1e6 ** 0.2
    return cf if M <= 1.0 else cf * (1.0 + 0.144 * M * M) ** -0.65


def cp_base(M):
    return 0.12 + 0.13 * M * M if M < 1.0 else min(0.25 / M, 1.43 / (M * M))


# ---------------------------------------------------------------------------
# Геометрия
# ---------------------------------------------------------------------------
@dataclass
class ProbeGeometry:
    sections_aft_to_nose: list
    total_mass: float
    name: str = "зонд"
    point_masses: list = field(default_factory=list)    # [(x от носка, м; масса, кг), ...]
    base_drag: bool = True
    cx_model: str = "smooth"                            # "smooth" — гладкая модель (по умолчанию),
                                                        # "legacy" — давление по прежней формуле Cx_cone,
                                                        # "table"  — таблица cx_table = (M, Cx)
    cx_table: tuple | None = None
    n_slices: int = 400                                 # слоёв на участок для интегралов

    def __post_init__(self):
        secs = list(reversed(self.sections_aft_to_nose))   # нос -> корма
        x = 0.0
        self.segs = []                                    # (x0, x1, r0, r1, Section), x0 — носовой
        for s in secs:
            L = s.length_mm / 1000
            self.segs.append((x, x + L, s.d_fore_mm / 2000, s.d_aft_mm / 2000, s))
            x += L
        self.length = x
        self.r_max = max(max(r0, r1) for _, _, r0, r1, _ in self.segs)
        self.d_ref = 2 * self.r_max
        self.S_ref = m.pi * self.r_max ** 2
        self._faces()
        self._mass_properties()
        self._normal_force()
        if self.cx_model not in ("smooth", "legacy", "table"):
            raise ValueError(f"cx_model: {self.cx_model!r}")
        if self.cx_model == "table":
            if self.cx_table is None:
                raise ValueError("cx_model='table' требует cx_table=(список M, список Cx).")
            Mt = np.asarray(self.cx_table[0], float)
            Ct = np.asarray(self.cx_table[1], float)
            if Mt.shape != Ct.shape:
                raise ValueError(f"cx_table: {Mt.size} значений M и {Ct.size} значений Cx.")
            if np.any(np.diff(Mt) < 0):
                raise ValueError("cx_table: значения M должны идти по возрастанию "
                                 f"(нарушено после M = {Mt[np.argmax(np.diff(Mt) < 0)]}).")
            self._table = (Mt, Ct)

    # --- торцы и уступы -------------------------------------------------------
    def _faces(self):
        """Плоские торцы: (x, r_внутр, r_наруж, обращён_к_потоку)."""
        f = []
        x0, _, r0, _, _ = self.segs[0]
        if r0 > 0:
            f.append((x0, 0.0, r0, True))                  # плоский носок
        for (_, xa, _, ra, _), (_, _, rb, _, _) in zip(self.segs, self.segs[1:]):
            if rb > ra:
                f.append((xa, ra, rb, True))               # передний уступ
            elif rb < ra:
                f.append((xa, rb, ra, False))              # задний уступ (донный)
        self.faces = f
        self._afterbody()

    def _afterbody(self):
        """
        Кормовая часть: сужающиеся к корме участки в конце профиля (кормовой конус,
        сферический обтекатель). Поток идёт по ним, пока не сорвётся:
          * на изломе контура с поворотом больше CORNER_SEP_DEG — срыв сразу на изломе;
          * на плавной поверхности — там, где наклон к оси превысит SMOOTH_SEP_DEG.
        Донное сопротивление считается на площади сечения в точке срыва π r_срыва²,
        безотрывная часть даёт только сопротивление разрежения на сверхзвуке (cp_boattail).
        Без сужающихся участков всё как раньше: дно — весь кормовой торец.
        """
        k = len(self.segs)
        while k > 0 and self.segs[k - 1][3] < self.segs[k - 1][2]:
            k -= 1                                          # segs[k:] — сужающийся хвост
        tail = self.segs[k:]
        slope_prev = (m.atan((self.segs[k - 1][3] - self.segs[k - 1][2]) /
                             (self.segs[k - 1][1] - self.segs[k - 1][0])) if k > 0 else 0.0)
        self.boattail = []                                  # (β, ΔA, x) безотрывных участков
        x_sep, r_sep = self.segs[-1][1], self.segs[-1][3]  # по умолчанию — до конца
        sep_found = False
        for x0, x1, r0, r1, _ in tail:
            beta = m.atan((r0 - r1) / (x1 - x0))            # наклон внутрь, > 0
            turn = slope_prev + beta                        # поворот контура на стыке
            if turn > m.radians(CORNER_SEP_DEG) * (1 + 1e-9) and not self.boattail:
                x_sep, r_sep, sep_found = x0, r0, True      # острый излом -> срыв сразу
                break
            if beta > m.radians(SMOOTH_SEP_DEG):
                x_sep, r_sep, sep_found = x0, r0, True
                break
            self.boattail.append((beta, m.pi * (r0 * r0 - r1 * r1), 0.5 * (x0 + x1)))
            slope_prev = -beta
        if not tail:
            x_sep, r_sep = self.segs[-1][1], self.segs[-1][3]
        self.x_sep, self.r_sep = x_sep, r_sep
        if r_sep > 0:
            self.faces.append((x_sep, 0.0, r_sep, False))   # дно (торец или зона срыва)

    # --- масса и инерция -------------------------------------------------------
    def _slices(self, seg):
        x0, x1, r0, r1, _ = seg
        n = self.n_slices
        xe = np.linspace(x0, x1, n + 1)
        xc = 0.5 * (xe[1:] + xe[:-1])
        dx = (x1 - x0) / n
        rc = r0 + (r1 - r0) * (xc - x0) / (x1 - x0)
        return xc, rc, dx

    def _mass_properties(self):
        vols, areas = [], []
        for seg in self.segs:
            x0, x1, r0, r1, _ = seg
            L = x1 - x0
            vols.append(m.pi * L / 3 * (r0 * r0 + r0 * r1 + r1 * r1))
            areas.append(m.pi * (r0 + r1) * m.hypot(L, r1 - r0))
        self.volume = sum(vols)
        self.wetted_area = sum(areas)
        m_given = sum(s.mass for *_, s in self.segs if s.mass is not None)
        m_points = sum(mp for _, mp in self.point_masses)
        free = [i for i, (*_, s) in enumerate(self.segs) if s.mass is None]
        for i in free:
            if self.segs[i][4].fill == "shell":
                raise ValueError(f"Оболочке {self.segs[i][4].name!r} нужна явная масса (mass=...).")
        rest = self.total_mass - m_given - m_points
        if rest < -1e-9 or (free and rest <= 0):
            raise ValueError(f"Сумма заданных масс ({m_given + m_points:.2f} кг) не согласуется "
                             f"с полной массой {self.total_mass} кг.")
        v_free = sum(vols[i] for i in free)
        self.seg_mass = [s.mass if s.mass is not None else rest * vols[i] / v_free
                         for i, (*_, s) in enumerate(self.segs)]
        # слои: масса, x, вклад в Ix, собственный поперечный момент слоя
        dm_all, x_all, ix_all, it_all = [], [], [], []
        for seg, ms in zip(self.segs, self.seg_mass):
            xc, rc, dx = self._slices(seg)
            s = seg[4]
            if s.fill == "solid":
                w = rc ** 2
                ix_k, it_k = 0.5 * rc ** 2, rc ** 2 / 4 + dx ** 2 / 12
            else:
                w = rc.copy()
                ix_k, it_k = rc ** 2, rc ** 2 / 2
            dm = ms * w / w.sum() if w.sum() > 0 else np.full_like(xc, ms / xc.size)
            dm_all.append(dm); x_all.append(xc); ix_all.append(dm * ix_k); it_all.append(dm * it_k)
        for xp, mp in self.point_masses:
            dm_all.append(np.array([mp])); x_all.append(np.array([xp]))
            ix_all.append(np.zeros(1)); it_all.append(np.zeros(1))
        dm = np.concatenate(dm_all); xs = np.concatenate(x_all)
        self.x_cm = float((dm * xs).sum() / dm.sum())
        self.Ix = float(np.concatenate(ix_all).sum())
        self.It = float(np.concatenate(it_all).sum() + (dm * (xs - self.x_cm) ** 2).sum())

    # --- нормальная сила, ЦД, демпфирование -----------------------------------
    def _normal_force(self):
        self.elements = []        # (имя, δ, ΔA, x_центра_прироста, C_Nα,i)
        for seg in self.segs:
            x0, x1, r0, r1, s = seg
            if r1 > r0:           # расширяется к корме — обращён к потоку
                delta = m.atan((r1 - r0) / (x1 - x0))
                xc, rc, _ = self._slices(seg)
                dA = m.pi * (r1 * r1 - r0 * r0)
                wA = rc                                   # dA/dx ∝ r
                xcp = float((wA * xc).sum() / wA.sum())
                self.elements.append((s.name, delta, dA, xcp, 2 * m.cos(delta) ** 2 * dA / self.S_ref))
        for x, ri, ro, fwd in self.faces:
            if fwd:
                self.elements.append(("уступ" if ri > 0 else "плоский носок", m.pi / 2,
                                      m.pi * (ro * ro - ri * ri), x, 0.0))
        self.cn_alpha = sum(e[4] for e in self.elements)
        self.x_cp = sum(e[4] * e[3] for e in self.elements) / self.cn_alpha if self.cn_alpha else float("nan")
        self.x_st = self.x_cp - self.x_cm
        self.cmq = -2 * sum(e[4] * ((e[3] - self.x_cm) / self.d_ref) ** 2 for e in self.elements)
        self.base_area = sum(m.pi * (ro * ro - ri * ri) for _, ri, ro, fwd in self.faces if not fwd)
        # трение — только там, где поток не сорвался (за точкой срыва — застойная зона)
        self.friction_area = sum(m.pi * (r0 + r1) * m.hypot(x1 - x0, r1 - r0)
                                 for x0, x1, r0, r1, _ in self.segs if x1 <= self.x_sep + 1e-12)

    # --- осевая сила -----------------------------------------------------------
    def _cp(self, M, delta):
        return cp_element_smooth(M, delta) if self.cx_model == "smooth" else cp_element(M, delta)

    def cx(self, M):
        """C_A(M) на S_ref."""
        if self.cx_model == "table":
            Mt, Ct = self._table
            return float(np.interp(M, Mt, Ct))
        c = sum(self._cp(M, d) * dA for _, d, dA, _, _ in self.elements) / self.S_ref
        c += cf_skin(M) * self.friction_area / self.S_ref
        c += sum(cp_boattail(M, b) * dA for b, dA, _ in self.boattail) / self.S_ref
        if self.base_drag:
            c += cp_base(M) * self.base_area / self.S_ref
        return c

    def cx_parts(self, M):
        if self.cx_model == "table":
            return {"таблица": self.cx(M)}
        p = {e[0] or "элемент": self._cp(M, e[1]) * e[2] / self.S_ref for e in self.elements}
        p["трение"] = cf_skin(M) * self.friction_area / self.S_ref
        if self.boattail:
            p["корма"] = sum(cp_boattail(M, b) * dA for b, dA, _ in self.boattail) / self.S_ref
        p["дно"] = cp_base(M) * self.base_area / self.S_ref if self.base_drag else 0.0
        return p

    @property
    def nose_half_angle_deg(self):
        x0, x1, r0, r1, _ = self.segs[0]
        return m.degrees(m.atan((r1 - r0) / (x1 - x0)))

    # --- в Body ---------------------------------------------------------------
    def body_kwargs(self):
        """Поля для descent_6dof.Body (y_cm, clp задаются отдельно)."""
        return dict(mass=self.total_mass, d_ref=self.d_ref, Ix=self.Ix, It=self.It,
                    x_st=self.x_st, cmq=self.cmq, cn_alpha=self.cn_alpha,
                    cone_half_angle_deg=self.nose_half_angle_deg)

    # --- вывод ---------------------------------------------------------------
    def describe(self):
        print(f"Геометрия «{self.name}»: L = {self.length * 1000:.1f} мм, d_ref = {self.d_ref * 1000:.1f} мм, "
              f"S_ref = {self.S_ref:.5f} м², V = {self.volume * 1e3:.2f} л, S_бок = {self.wetted_area:.4f} м²")
        print("  участки от носка:   x, мм          D, мм          масса, кг  заполнение")
        rows = []                                  # подряд идущие участки с одним именем — одной строкой
        for (x0, x1, r0, r1, s), ms in zip(self.segs, self.seg_mass):
            if rows and rows[-1][0] == s.name and s.name:
                n_, a, _, ra, _, mm, f_ = rows[-1]
                rows[-1] = (n_, a, x1, ra, r1, mm + ms, f_)
            else:
                rows.append((s.name, x0, x1, r0, r1, ms, s.fill))
        for name, x0, x1, r0, r1, ms, fill in rows:
            print(f"    {name:14s} {x0 * 1000:6.1f}–{x1 * 1000:6.1f}   {r0 * 2000:6.1f} → {r1 * 2000:6.1f}"
                  f"   {ms:8.2f}   {fill}")
        if self.boattail or self.r_sep < self.segs[-1][3] or self.x_sep < self.length:
            print(f"  срыв потока на корме: x = {self.x_sep * 1000:.1f} мм, Ø{self.r_sep * 2000:.1f} мм, "
                  f"площадь дна {self.base_area / self.S_ref:.2f} миделя")
        for xp, mp in self.point_masses:
            print(f"    точечная масса  x = {xp * 1000:6.1f} мм   {mp:8.2f} кг")
        print(f"  x_цм = {self.x_cm * 1000:.1f} мм, x_цд = {self.x_cp * 1000:.1f} мм от носка, "
              f"запас x_st = {self.x_st * 1000:.1f} мм ({self.x_st / self.d_ref:.2f} калибра)")
        print(f"  Ix = {self.Ix:.4f}, It = {self.It:.4f} кг·м², C_Nα = {self.cn_alpha:.3f} 1/рад, "
              f"C_mq = {self.cmq:.2f}")
        for Mach in (0.3, 0.95, 2.0, 10.0):
            parts = ", ".join(f"{k} {v:.4f}" for k, v in self.cx_parts(Mach).items())
            print(f"  C_A(M = {Mach:g}) = {self.cx(Mach):.4f}  [{parts}]")

    def plot(self, ax=None):
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3.5))
        xs = [self.segs[0][0]] + [x1 for _, x1, *_ in self.segs]
        pts = [(self.segs[0][0], self.segs[0][2])]
        for x0, x1, r0, r1, _ in self.segs:
            pts += [(x0, r0), (x1, r1)]
        px = np.array([p[0] for p in pts]) * 1000
        pr = np.array([p[1] for p in pts]) * 1000
        ax.plot(px, pr, "k"); ax.plot(px, -pr, "k")
        for x in xs:
            ax.axvline(x * 1000, color="0.85", lw=0.6)
        ax.plot([self.x_cm * 1000], [0], "o", color="tab:blue", label=f"ЦМ {self.x_cm * 1000:.0f} мм")
        ax.plot([self.x_cp * 1000], [0], "^", color="tab:red", label=f"ЦД {self.x_cp * 1000:.0f} мм")
        ax.set_aspect("equal"); ax.set_xlabel("x от носка, мм"); ax.set_ylabel("r, мм")
        ax.set_title(self.name); ax.legend(loc="upper left", fontsize=9)
        return ax


# ---------------------------------------------------------------------------
# Готовые геометрии
# ---------------------------------------------------------------------------
def probe_1200(total_mass=120.0, skirt_mass=6.0, point_masses=(), base_drag=True,
               cx_model="smooth", cx_table=None, fairing_half_angle_deg=10.0,
               aft_dome_height_mm=None, aft_dome_mass=1.5):
    """
    Зонд длиной 1200 мм («Марс-96 / вариант 04», Probe_1200.png). От кормы к носку:
      юбка-конус Ø309,7 → Ø170, 315 мм (полный угол 25°), тонкая металлическая оболочка;
      цилиндр Ø170, 174,4 мм;
      наплыв — конический переход Ø170 → Ø120 с полууглом fairing_half_angle_deg
        (10° -> 141,8 мм); его длина берётся из цилиндра Ø120, общая длина остаётся 1200 мм.
        fairing_half_angle_deg=None — плоский уступ, как на чертеже;
      кормовой сферический обтекатель на торце юбки (aft_dome_height_mm; 154,85 — полусфера,
        None — плоский торец, как на чертеже), тонкая оболочка массой aft_dome_mass.
        Он удлиняет аппарат на свою высоту;
      цилиндр Ø120, 440 мм минус длина наплыва;
      носовой конус Ø120 → острие, 270,6 мм (полный угол 25°).
    Масса юбки — оценка (сталь ~3 мм по площади 0,24 м² ≈ 6 кг), остальная масса
    распределена по объёму корпуса. Замените своими данными, когда будет весовая сводка.
    """
    L120 = 440.0
    mid = [cylinder(174.4, 170.0, name="цилиндр Ø170")]
    if fairing_half_angle_deg:
        Lf = (170.0 - 120.0) / 2 / m.tan(m.radians(fairing_half_angle_deg))
        if Lf >= L120:
            raise ValueError(f"Наплыв длиной {Lf:.1f} мм не помещается в цилиндр Ø120 ({L120} мм).")
        mid.append(Section(Lf, 170.0, 120.0, name="наплыв"))
        L120 -= Lf
    name = ("Зонд 1200 мм, наплыв " + f"{fairing_half_angle_deg:g}°" if fairing_half_angle_deg
            else "Зонд 1200 мм (вариант 04), уступ")
    dome = []
    if aft_dome_height_mm:
        dome = spherical_cap(309.7, aft_dome_height_mm, mass=aft_dome_mass)
        name += f", кормовой обтекатель h = {aft_dome_height_mm:g} мм"
    return ProbeGeometry([
        *dome,
        Section(315.0, 309.7, 170.0, name="юбка", fill="shell", mass=skirt_mass),
        *mid,
        cylinder(L120, 120.0, name="цилиндр Ø120"),
        Section(270.6, 120.0, 0.0, name="носовой конус"),
    ], total_mass=total_mass, name=name,
        point_masses=list(point_masses), base_drag=base_drag, cx_model=cx_model, cx_table=cx_table)


def single_cone(half_angle_deg, length_m, small_radius_m, total_mass=120.0, base_drag=True):
    """Прежняя геометрия одним конусом, но с расчётом по профилю (для сравнения)."""
    r1 = small_radius_m + length_m * m.tan(m.radians(half_angle_deg))
    return ProbeGeometry([Section(length_m * 1000, 2000 * r1, 2000 * small_radius_m, name="конус")],
                         total_mass=total_mass, name=f"Конус θ = {half_angle_deg}°", base_drag=base_drag)


if __name__ == "__main__":
    import sys
    g = probe_1200()
    g.describe()
    import matplotlib
    if "--no-show" in sys.argv:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g.plot()
    plt.tight_layout()
    if "--no-show" in sys.argv:
        plt.savefig("probe_geometry.png", dpi=130)
    else:
        plt.show()
