# -*- coding: utf-8 -*-
"""
Q1 / q1_collision_solver.py
理想条件下的最佳策略 —— 弹性碰撞 + 鼓的一维简谐上升 ODE 闭式解



本脚本职责 (单一职责):
    1) 封装 IdealStrategySolver 类, 实现球-鼓一维完全弹性碰撞与鼓 ODE 的全部闭式解;
    2) 对题目工况 (n=8, l=1.7 m) 在若干代表性 (h_b, q) 组合下求出完整策略量;
    3) 将求解结果持久化为 同目录 CSV: q1_collision_results.csv。


"""

import os
import sys
import math
import numpy as np
import pandas as pd

# 引入根目录共享常量
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

HERE = os.path.dirname(os.path.abspath(__file__))


class IdealStrategySolver:
    """
    理想条件下颠球最优策略求解器。

    物理设定 (论文 §2 假设):
      - 忽略空气阻力, 球-鼓视为同一直线上的完全弹性碰撞;
      - 鼓自下偏位置 z0 由水平静止开始, n 根绳拉力均为 F 且恒定, 合力竖直向上;
      - 鼓位置 z(t) 满足 m2 z'' = -nF z/l - m2 g, z(0)=z0, z'(0)=0;
      - 鼓在上升至最大速度点 (1/4 周期) 处与球碰撞。

    自由度: 给定 (h_b, q) 即可确定 F, T_a, z0, v2 等全部其余量。
    """

    def __init__(self, n, l, m1=C.M_BALL, m2=C.M_DRUM, g=C.G):
        self.n = n              # 队员人数
        self.l = l              # 绳长 (m)
        self.m1 = m1            # 球质量 (kg)
        self.m2 = m2            # 鼓质量 (kg)
        self.g = g              # 重力加速度
        self.k = m2 / m1        # 质量比 k = m2/m1
        self.A = n / (l * m2)   # A = n/(l*m2)   (论文 式13 下方定义)

    # ---------- 球的飞行过程 (式1,2) ----------
    def ball_velocity_from_height(self, hb):
        """由反弹高度 hb 反推碰撞后球速 vb = sqrt(2 g hb)。"""
        return math.sqrt(2.0 * self.g * hb)

    def ball_flight_time(self, hb):
        """球上升到最高点的时间 tb = sqrt(2 hb / g);  来回时间 Tb = 2 tb。"""
        tb = math.sqrt(2.0 * hb / self.g)
        return tb, 2.0 * tb

    # ---------- 碰撞所需鼓速 (式10) ----------
    def required_drum_velocity(self, hb):
        """
        要求颠球高度不变 (v1' = -v1), 碰撞瞬间鼓速:
            v2 = sqrt(2 g hb) / k
        """
        return math.sqrt(2.0 * self.g * hb) / self.k

    # ---------- 闭式解: 由 (hb, q) 给出 AF, F, Ta, z0 (式15~18) ----------
    def solve(self, hb, q):
        """
        输入: hb 颠球(反弹)高度 (m), q 施力时间占下落时间比 (0<q<=1)。
        输出: dict, 含全部策略量。
        """
        assert 0.0 < q <= 1.0, "比例系数 q 必须满足 0 < q <= 1"
        g, k, A = self.g, self.k, self.A

        # 球飞行量
        vb = self.ball_velocity_from_height(hb)
        tb, Tb = self.ball_flight_time(hb)

        # 式16:  A*F = g*pi^2 / (8 q^2 hb)
        AF = g * math.pi**2 / (8.0 * q**2 * hb)
        # 式17:  F = g*pi^2*l*m2 / (8 q^2 n hb)  = AF / A
        F = AF / A
        # 周期与施力时间
        period = 2.0 * math.pi / math.sqrt(AF)        # 鼓 ODE 周期 2π/sqrt(AF)
        Ta = math.pi / (2.0 * math.sqrt(AF))          # 1/4 周期 = 施力时间 (式14下)
        Ta_check = q * math.sqrt(2.0 * hb / g)        # 式15 另一表达, 应与 Ta 相等

        # 式18:  z0 = -4 hb (2 q^2/pi^2 + q/(k*pi))   (向下为负)
        z0 = -4.0 * hb * (2.0 * q**2 / math.pi**2 + q / (k * math.pi))

        # 碰撞瞬间鼓速 (用 ODE 速度幅值核验): v(Ta) = -(z0 + g/AF)*sqrt(AF)
        v_drum_ode = -(z0 + g / AF) * math.sqrt(AF)
        v_drum_req = self.required_drum_velocity(hb)   # 式10 要求值, 应与上式相等

        return {
            "n": self.n, "l_m": self.l, "k": k, "A": A,
            "hb_m": hb, "q": q,
            "vb_ms": vb, "tb_s": tb, "Tb_s": Tb,
            "AF": AF, "F_N": F,
            "period_s": period, "Ta_s": Ta, "Ta_check_s": Ta_check,
            "z0_m": z0,
            "v_drum_ode_ms": v_drum_ode, "v_drum_req_ms": v_drum_req,
        }


def main():
    # 题目工况: Q2 给定 n=8, l=1.7 m; 这里复用作为 Q1 数值示例的几何工况
    solver = IdealStrategySolver(n=C.Q2_N, l=C.Q2_L)

    # 代表性组合:
    #  hb = 0.40 m  (题目最低门槛, 球须离鼓面 ≥ 40 cm)
    #  hb = 0.60 m  (Q4 工况反弹高度, 便于横向对照)
    #  q  = {0.5, 1.0}  比例系数两档
    cases = []
    for hb in (0.40, 0.60):
        for q in (0.5, 1.0):
            cases.append(solver.solve(hb, q))

    df = pd.DataFrame(cases)
    # 列顺序整理
    cols = ["n", "l_m", "k", "A", "hb_m", "q",
            "vb_ms", "tb_s", "Tb_s",
            "AF", "F_N", "period_s", "Ta_s", "Ta_check_s",
            "z0_m", "v_drum_ode_ms", "v_drum_req_ms"]
    df = df[cols]

    out_csv = os.path.join(HERE, "q1_collision_results.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 控制台校验输出
    pd.set_option("display.float_format", lambda x: f"{x:.6f}")
    pd.set_option("display.width", 200)
    print("=== Q1 弹性碰撞 + 鼓ODE 闭式解 (n=8, l=1.7 m) ===")
    print(df.to_string(index=False))
    print(f"\n[已保存] {out_csv}")

    # 自洽性校验: Ta vs Ta_check, 以及 ODE鼓速 vs 式10要求鼓速
    err_Ta = np.abs(df["Ta_s"] - df["Ta_check_s"]).max()
    err_v = np.abs(df["v_drum_ode_ms"] - df["v_drum_req_ms"]).max()
    print(f"\n[自洽校验] max|Ta - Ta_check|          = {err_Ta:.3e} s   (应≈0)")
    print(f"[自洽校验] max|v_drum_ode - v_drum_req| = {err_v:.3e} m/s (应≈0)")


if __name__ == "__main__":
    main()
