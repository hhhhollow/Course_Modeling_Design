# -*- coding: utf-8 -*-
"""
Q4 / q4_adjustment_solver.py
倾斜后的调整策略 —— 求解器封装

依据: 毛紫阳 等.《"同心协力"策略研究》§5 (表5、表6)。

物理场景:
  球反弹后偏离竖直方向 β=1°, 偏斜方位投影在相邻两队员(1号/2号)之间,
  与两人夹角之比 1:2。需要队员调整拉绳策略, 使鼓面在碰撞时倾斜 β/2,
  利用镜面反射原理将球弹回竖直方向。

策略(论文 §5):
  - 忽略鼓面倾斜对碰撞的影响
  - 使鼓面在球偏斜方位倾斜 β/2 = 0.5°
  - 1号、2号队员用力较大, 所有队员发力时机推迟 0.03s

本脚本职责(单一职责): 封装 AdjustmentSolver, 提供
  - target_geometry():      球偏斜几何 → 目标鼓面倾角/方位
  - calibrate_teval():      标定评估窗口 t_eval(使论文力值产生目标倾角)
  - optimize_forces():      优化 F₁,F₂ 使鼓面倾角匹配目标
  - tilt_error_signed():    由鼓面法向量 → 沿偏斜方向的有符号倾角误差
  - monte_carlo():          力度/时机误差的蒙特卡洛评估
不绘图、不直接写表(由 q4_table*_simulate.py 负责)。

注: 论文表6「球反弹倾斜角」即鼓面倾角偏差在球偏斜方向上的有符号分量(度),
    而非镜面反射后的球偏斜角(后者约为前者2倍); 论文 §5 明确
    "不考虑鼓面倾斜对碰撞的影响", 故直接取倾角偏差。
"""
import os, sys
import numpy as np
from scipy.optimize import minimize_scalar, minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Q2"))
import config as C
from q2_tilt_solver import DrumTiltSolver

HERE = os.path.dirname(os.path.abspath(__file__))


class AdjustmentSolver:
    """倾斜球反弹方向调整的求解器。"""

    def __init__(self, n=C.Q4_N, l=C.Q4_L, hb=C.Q4_HB,
                 beta_deg=C.Q4_BALL_TILT_DEG, az_ratio=C.Q4_AZ_RATIO):
        self.n = n
        self.l = l
        self.hb = hb
        self.beta = np.radians(beta_deg)    # 球偏斜角(rad)
        self.beta_deg = beta_deg

        # 队员方位角 γ_i = 2π(i-1)/n
        self.gamma = 2 * np.pi * np.arange(n) / n

        # ---- 球偏斜方位 ----
        # 偏斜方向在1号(γ₁=0)和2号(γ₂=2π/n)之间, 夹角之比 r1:r2
        r1, r2 = az_ratio
        self.phi_ball = self.gamma[0] + (self.gamma[1] - self.gamma[0]) * r1 / (r1 + r2)
        # = 2π/n × 1/3 = 2π/30 = 12°

        # 偏斜方向单位向量(水平面)
        self.d_ball = np.array([np.cos(self.phi_ball), np.sin(self.phi_ball)])

        # ---- 目标鼓面倾斜 ----
        # 镜面反射: 鼓面在球来向侧抬高, 法向量偏离竖直 β/2,
        # 法向量水平投影指向 φ_ball + π(与球偏斜反向)
        self.target_tilt = self.beta / 2.0            # 0.5° (rad)
        self.target_azimuth = self.phi_ball + np.pi   # 192° (rad)

        # 目标法向量(世界系, 单位向量)
        a = self.target_tilt
        p = self.target_azimuth
        self.target_normal = np.array([
            np.sin(a) * np.cos(p),
            np.sin(a) * np.sin(p),
            np.cos(a),
        ])

        # ---- 基准力(制度B, n=10) ----
        rg = C.Q3_REGIME["B"]
        self.F_std = rg["F_std"][n]         # 82.18 N
        self.d0 = rg["d0"]                  # 0.110 m
        self.base_win = rg["win"]           # 0.16 s (Q3 评估窗口)

        # Q4 时机误差功率律参数
        self.a_t = C.Q4_A_T                 # 20.2
        self.p_t = C.Q4_P_T                 # 0.213

        # 基准时机延迟
        self.tb = np.sqrt(2 * hb / C.G)     # 0.3499 s
        self.timing_delay = 0.03             # 额外推迟 0.03 s

        # DrumTiltSolver 实例
        self.solver = DrumTiltSolver(n=n, l=l, d0=self.d0)

    # ================================================================
    # 几何信息
    # ================================================================
    def target_geometry(self):
        """返回目标几何的字典描述。"""
        return {
            "beta_deg": self.beta_deg,
            "phi_ball_deg": np.degrees(self.phi_ball),
            "target_tilt_deg": np.degrees(self.target_tilt),
            "target_azimuth_deg": np.degrees(self.target_azimuth),
            "target_normal": self.target_normal,
            "F_std": self.F_std,
            "d0": self.d0,
        }

    # ================================================================
    # 正向求解: 给定力 → 鼓面法向量
    # ================================================================
    def _solve_normal(self, F_array, t_eval):
        """返回 t_eval 时刻的鼓面法向量(世界系)。"""
        res = self.solver.solve_case(
            F_array, np.zeros(self.n),
            t_eval=t_eval, calib=1.0,
        )
        return res["normal_at_eval"], res

    # ================================================================
    # 标定 t_eval: 使论文表5的力值产生目标倾角
    # ================================================================
    def calibrate_teval(self, F_paper=None):
        """
        用论文表5的力值反推 t_eval, 使鼓面倾角 = target_tilt。
        返回标定后的 t_eval。
        """
        if F_paper is None:
            F_paper = np.full(self.n, self.F_std)
            F_paper[0] = 120.47
            F_paper[1] = 101.39

        def obj(t_eval):
            n_actual, _ = self._solve_normal(F_paper, t_eval)
            tilt_actual = np.arccos(np.clip(n_actual[2], -1, 1))
            return (tilt_actual - self.target_tilt) ** 2

        result = minimize_scalar(obj, bounds=(0.05, 0.20), method="bounded")
        self._t_eval_calib = result.x
        return result.x

    # ================================================================
    # 优化: 求 F₁, F₂ 使鼓面法向量匹配目标
    # ================================================================
    def optimize_forces(self, t_eval):
        """
        给定 t_eval, 优化 F₁(0号), F₂(1号) 使鼓面法向量匹配目标。
        其余队员力保持 F_std。
        返回 (F₁, F₂, 实际法向量, 实际倾角°, 实际方位°)。
        """
        target_nx = self.target_normal[0]
        target_ny = self.target_normal[1]

        def objective(x):
            F1, F2 = x
            F = np.full(self.n, self.F_std)
            F[0] = F1
            F[1] = F2
            n_actual, _ = self._solve_normal(F, t_eval)
            err = (n_actual[0] - target_nx)**2 + (n_actual[1] - target_ny)**2
            return err

        x0 = [self.F_std * 1.5, self.F_std * 1.2]
        result = minimize(objective, x0, method="Nelder-Mead",
                          options={"xatol": 0.001, "fatol": 1e-14, "maxiter": 2000})
        F1, F2 = result.x
        F = np.full(self.n, self.F_std)
        F[0] = F1
        F[1] = F2
        n_actual, _ = self._solve_normal(F, t_eval)
        tilt_actual = np.degrees(np.arccos(np.clip(n_actual[2], -1, 1)))
        az_actual = np.degrees(np.arctan2(n_actual[1], n_actual[0])) % 360

        return {
            "F1": F1, "F2": F2,
            "F_array": F,
            "normal": n_actual,
            "tilt_deg": tilt_actual,
            "azimuth_deg": az_actual,
            "converged": result.success,
        }

    # ================================================================
    # 有符号倾角误差: 鼓面法向量偏差沿球偏斜方向的投影
    # ================================================================
    def tilt_error_signed(self, n_actual):
        """
        计算鼓面倾角偏差在球偏斜方向上的有符号分量(度)。

        δn = n_actual - n_target (法向量偏差)
        正值: 修正不足(球仍向原方向偏斜)
        负值: 修正过度(球反向偏斜)

        论文表6「球反弹倾斜角」即此量(论文 §5 明确 "不考虑鼓面倾斜对碰撞的影响")。
        """
        dn = n_actual - self.target_normal
        proj = dn[0] * self.d_ball[0] + dn[1] * self.d_ball[1]
        return np.degrees(proj)   # 小角度: arcsin(x) ≈ x

    # ================================================================
    # 蒙特卡洛: 力度/时机误差下的有符号倾角偏差
    # ================================================================
    def monte_carlo(self, F_plan, t_eval, sigma, sigma_t,
                    n_sim=500, seed=2019):
        """
        在 F_plan 基础上叠加随机误差, 统计有符号倾角偏差的均值和标准差。

        力度误差:  dF ~ N(0, σ)
        时机误差:  等效力 σ_Ft = a_t × σt^p_t (功率律, Q4 几何标定),
                   每人附加 dFt ~ N(0, σ_Ft)
        """
        rng = np.random.default_rng(seed)
        errors = np.zeros(n_sim)

        sigma_Ft = self.a_t * (sigma_t ** self.p_t) if sigma_t > 0 else 0.0

        for i in range(n_sim):
            dF = rng.normal(0.0, sigma, self.n) if sigma > 0 else np.zeros(self.n)
            dFt = rng.normal(0.0, sigma_Ft, self.n) if sigma_Ft > 0 else np.zeros(self.n)
            F_eff = np.clip(F_plan + dF + dFt, 0.0, None)
            n_actual, _ = self._solve_normal(F_eff, t_eval)
            errors[i] = self.tilt_error_signed(n_actual)

        return {
            "mean": float(errors.mean()),
            "std": float(errors.std()),
            "samples": errors,
        }


if __name__ == "__main__":
    s = AdjustmentSolver()
    geo = s.target_geometry()
    print("=== Q4 Solver self-check ===")
    print(f"  phi_ball = {geo['phi_ball_deg']:.2f} deg")
    print(f"  target_tilt = {geo['target_tilt_deg']:.3f} deg")
    print(f"  target_azimuth = {geo['target_azimuth_deg']:.2f} deg")
    print(f"  F_std = {geo['F_std']:.2f} N, d0 = {geo['d0']:.3f} m")
    print(f"  a_t = {s.a_t}, p_t = {s.p_t}")

    # 标定 t_eval
    t_eval = s.calibrate_teval()
    print(f"  calibrated t_eval = {t_eval:.5f} s")

    # 优化
    opt = s.optimize_forces(t_eval)
    print(f"  optimized F1 = {opt['F1']:.2f} N (paper: 120.47)")
    print(f"  optimized F2 = {opt['F2']:.2f} N (paper: 101.39)")
    print(f"  tilt = {opt['tilt_deg']:.3f} deg, azimuth = {opt['azimuth_deg']:.2f} deg")

    # 理想倾角误差验证
    te = s.tilt_error_signed(opt["normal"])
    print(f"  ideal tilt error = {te:.4f} deg (should ~0)")

    # 快速蒙特卡洛验证
    mc = s.monte_carlo(opt["F_array"], t_eval, sigma=1.0, sigma_t=0.02, n_sim=50)
    print(f"  MC(σ=1,σt=0.02,n50): mean={mc['mean']:.4f} std={mc['std']:.4f}")
    print(f"    paper: mean=0.02, std=0.19")
