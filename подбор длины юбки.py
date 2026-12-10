import math as m
import penetrator_grunt_venera as p

QK = 25.0
S = p.SEDIMENT
spec = ((S['sigma_c'], S['rho_s'], float('inf')),)   # однородный осадок

for D in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    p.D_SKIRT = D
    p.R_SKIRT = D / 2
    # длина хвостовой части ровно под юбку (не короче 0.7 м)
    L_aft = max(0.7, (p.R_SKIRT - p.R_BODY) / m.tan(m.radians(QK / 2)))
    p.L_TOT = p.L_FORE + L_aft
    for V0 in (50, 100, 135):
        _, _, x_fore, x_aft, g_fore, g_aft, _, _ = p.worker(V0, QK, spec, False)
        print(f'D={D:.1f} м  L={p.L_TOT:.2f} м  V0={V0}:  '
              f'передняя {x_fore:.2f} м, хвостовая {x_aft:.2f} м, '
              f'перегрузка {g_fore:.0f} / {g_aft:.0f} g')