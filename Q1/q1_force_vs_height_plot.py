# -*- coding: utf-8 -*-
"""
Q1 / q1_force_vs_height_plot.py   —— 单图单脚本

图: 绳上拉力 F 随颠球(反弹)高度 hb 的关系曲线 (不同比例系数 q)。
依据: 论文式(17)  F = g*pi^2*l*m2 / (8 q^2 n hb)。
      论文 §2 末: 当 q 确定时, F 关于 hb 单调(递减)。

输出 (同目录):
    q1_force_vs_height.png  (DPI=300)
    q1_force_vs_height.csv
工况: n=8, l=1.7 m;  hb ∈ [0.40, 1.20] m;  q ∈ {0.4, 0.6, 0.8, 1.0}。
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

    hb_arr = np.linspace(0.40, 1.20, 81)      # 反弹高度区间 (≥40cm门槛)
    q_list = [0.4, 0.6, 0.8, 1.0]
    palette = [COLORS["red"], COLORS["orange"], COLORS["green"], COLORS["blue"]]

    # 计算 & 收集
    data = {"hb_m": hb_arr}
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    for q, col in zip(q_list, palette):
        F = np.array([solver.solve(hb, q)["F_N"] for hb in hb_arr])
        data[f"F_q{q}"] = F
        ax.plot(hb_arr * 100, F, color=col, label=f"q = {q}")

    # 持久化 CSV
    pd.DataFrame(data).to_csv(os.path.join(HERE, "q1_force_vs_height.csv"),
                             index=False, encoding="utf-8-sig")

    # 题目门槛参考线 (hb=40cm)
    ax.axvline(40, color=COLORS["gray"], ls=":", lw=1.3)
    ax.text(40.8, ax.get_ylim()[1] * 0.92, "门槛 $h_b$=40 cm",
            fontsize=10, color=COLORS["gray"])

    ax.set_xlabel("颠球高度 $h_b$ / cm")
    ax.set_ylabel("绳上拉力 $F$ / N")
    ax.set_title(f"绳上拉力随颠球高度的变化  (n={n}, l={l} m)")
    ax.legend(title="施力时间比 q", framealpha=0.9)
    fig.tight_layout()
    save(fig, os.path.join(HERE, "q1_force_vs_height.png"))

    print("[Q1-图2] 拉力-颠球高度")
    for q in q_list:
        f40 = solver.solve(0.40, q)["F_N"]
        f120 = solver.solve(1.20, q)["F_N"]
        print(f"  q={q}: F(40cm)={f40:.2f} N -> F(120cm)={f120:.2f} N (单调递减)")
    print("  已保存 q1_force_vs_height.png / q1_force_vs_height.csv")


if __name__ == "__main__":
    main()
