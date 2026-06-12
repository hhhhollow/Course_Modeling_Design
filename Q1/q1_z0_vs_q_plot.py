# -*- coding: utf-8 -*-
"""
Q1 / q1_z0_vs_q_plot.py   —— 单图单脚本

图: 鼓初始下偏距离 |z0| 随施力时间比 q 的关系曲线 (不同颠球高度 hb)。
依据: 论文式(18)  z0 = -4 hb (2 q^2/pi^2 + q/(k*pi))  (向下为负, 取绝对值作图)。

输出 (同目录):
    q1_z0_vs_q.png  (DPI=300)
    q1_z0_vs_q.csv
工况: n=8, l=1.7 m;  q ∈ (0,1];  hb ∈ {0.40, 0.60, 0.80} m。
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from plot_style import apply_style, save, COLORS
import matplotlib.pyplot as plt
from q1_collision_solver import IdealStrategySolver

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    n, l = C.Q2_N, C.Q2_L
    solver = IdealStrategySolver(n=n, l=l)

    q_arr = np.linspace(0.02, 1.0, 99)
    hb_list = [0.40, 0.60, 0.80]
    palette = [COLORS["blue"], COLORS["orange"], COLORS["green"]]

    data = {"q": q_arr}
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    for hb, col in zip(hb_list, palette):
        z0_abs = np.array([abs(solver.solve(hb, q)["z0_m"]) for q in q_arr]) * 100
        data[f"z0_abs_cm_hb{hb}"] = z0_abs
        ax.plot(q_arr, z0_abs, color=col, label=f"$h_b$ = {int(hb*100)} cm")

    pd.DataFrame(data).to_csv(os.path.join(HERE, "q1_z0_vs_q.csv"),
                             index=False, encoding="utf-8-sig")

    ax.set_xlabel("施力时间比 $q$ ( = $T_a$ / $t_b$ )")
    ax.set_ylabel("鼓初始下偏距离 $|z_0|$ / cm")
    ax.set_title(f"鼓初始下偏距离随施力时间比的变化  (n={n}, l={l} m)")
    ax.legend(title="颠球高度", framealpha=0.9)
    fig.tight_layout()
    save(fig, os.path.join(HERE, "q1_z0_vs_q.png"))

    print("[Q1-图3] 下偏距离-q")
    for hb in hb_list:
        z_lo = abs(solver.solve(hb, 0.02)["z0_m"]) * 100
        z_hi = abs(solver.solve(hb, 1.0)["z0_m"]) * 100
        print(f"  hb={hb}m: |z0|(q=0.02)={z_lo:.2f}cm -> |z0|(q=1)={z_hi:.2f}cm (单调递增)")
    print("  已保存 q1_z0_vs_q.png / q1_z0_vs_q.csv")


if __name__ == "__main__":
    main()
