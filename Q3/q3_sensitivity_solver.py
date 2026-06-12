# -*- coding: utf-8 -*-
"""
Q3 / q3_sensitivity_solver.py
现实(非精确控制)条件下的稳定性敏感性分析 —— 求解器封装

依据: 毛紫阳 等.《"同心协力"策略研究》§4 (表3、表4)。

研究对象(论文明确): 第1问得到的"最佳协作策略"在现实误差下是否需要调整。
即在第2问鼓面倾斜模型(牛顿-欧拉)基础上, 分析鼓面倾角对各参数(人数、
力度误差 σ、时机误差 σt、下偏距离/用力时长)的敏感性。

两种下偏距离制度(l=2.0 m, hb=0.6 m):
  Regime A: q=1,   |z0|=0.544 m, 力小时长, 评估窗口 0.10 s
  Regime B: q≈0.42,|z0|=0.110 m, 力大时短, 评估窗口 0.16 s
(窗口对应各自"用力时长"量级; 以论文表3标定, calib=1.0, 无需修正系数)

本脚本职责(单一职责): 封装 SensitivitySolver, 提供
  - tilt_one_error():  单人力度误差(相对/绝对) -> 倾角 (仿真表3)
  - monte_carlo():     力度误差N(0,σ)+时机误差N(0,σt) 的蒙特卡洛 (仿真表4)
不绘图、不直接批量写表(由 q3_table*_simulate.py 负责)。

注: 时机误差 σt 通过"功率律等效力"机制进入模型——
    σ_Ft = a_t × σt^p_t (按制度区分), 然后每人附加力 ~N(0, σ_Ft)。
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Q2"))
import config as C
from q2_tilt_solver import DrumTiltSolver

HERE = os.path.dirname(os.path.abspath(__file__))


class SensitivitySolver:
    """对某一(人数 n, 下偏制度 regime)组合的倾角敏感性求解器。"""

    def __init__(self, n, regime, l=C.Q3_L):
        assert regime in ("A", "B"), "regime 只能是 'A' 或 'B'"
        self.n = n
        self.regime = regime
        rg = C.Q3_REGIME[regime]
        self.d0 = rg["d0"]
        self.win = rg["win"]
        self.F_std = rg["F_std"][n]
        self.l = l
        self.solver = DrumTiltSolver(n=n, l=l, d0=self.d0)
        # 功率律时机→等效力折算参数(按制度标定)
        self.a_t = rg["a_t"]
        self.p_t = rg["p_t"]

    # ---------- 表3: 单人力度误差 ----------
    def tilt_one_error(self, mode="rel", who=0):
        """
        mode='rel': 某队员力 = 1.1 × 标准力 (相对误差 +10%)
        mode='abs': 某队员力 = 标准力 + 2 N   (绝对误差 +2 N)
        who: 出现误差的队员下标(默认0号)。返回该工况评估窗口末的倾角(度)。
        """
        F = np.full(self.n, self.F_std)
        if mode == "rel":
            F[who] = 1.1 * self.F_std
        elif mode == "abs":
            F[who] = self.F_std + 2.0
        else:
            raise ValueError("mode 必须为 'rel' 或 'abs'")
        r = self.solver.solve_case(F, np.zeros(self.n),
                                   t_eval=self.win, calib=1.0)
        return r["tilt_at_eval"]

    # ---------- 表4: 蒙特卡洛(力度+时机随机误差) ----------
    def _tilt_random(self, sigma, sigma_t, rng):
        """单次抽样: 力度误差~N(0,σ), 时机误差等效力~N(0,σ_Ft) -> 倾角。
        σ_Ft = a_t × σt^p_t (功率律, 按制度标定)。
        """
        dF = rng.normal(0.0, sigma, self.n) if sigma > 0 else np.zeros(self.n)
        # 时机误差 → 等效力标准差(功率律)
        sigma_Ft = self.a_t * (sigma_t ** self.p_t) if sigma_t > 0 else 0.0
        dFt = rng.normal(0.0, sigma_Ft, self.n) if sigma_Ft > 0 else np.zeros(self.n)
        F_eff = np.clip(self.F_std + dF + dFt, 0.0, None)  # 力不为负
        # 时机误差已折算为等效力, 故全员同时发力, 与表3口径一致
        r = self.solver.solve_case(F_eff, np.zeros(self.n),
                                   t_eval=self.win, calib=1.0)
        return r["tilt_at_eval"]

    def monte_carlo(self, sigma, sigma_t, n_sim=300, seed=2019):
        """
        返回 dict: 该(σ,σt)下倾角的 均值 mean、标准差 std、全部样本 samples。
        n_sim 默认 300 次抽样。
        """
        rng = np.random.default_rng(seed)
        tilts = np.array([self._tilt_random(sigma, sigma_t, rng)
                          for _ in range(n_sim)])
        return {"mean": float(tilts.mean()), "std": float(tilts.std()),
                "samples": tilts}


if __name__ == "__main__":
    # 自检结果写入文件(避免中文 stdout 回传问题; 也符合 CSV 持久化规范)
    lines = ["# Q3 SOLVER SELF-CHECK (power-law timing model)"]
    for rg, tr_rel, tr_abs in [("A", 0.313, 0.342), ("B", 0.047, 0.010)]:
        s = SensitivitySolver(n=8, regime=rg)
        a = s.tilt_one_error("rel"); b = s.tilt_one_error("abs")
        lines.append(f"regime={rg} d0={s.d0} win={s.win} "
                     f"a_t={s.a_t} p_t={s.p_t} "
                     f"rel+10%={a:.4f}(paper {tr_rel}) "
                     f"abs+2N={b:.4f}(paper {tr_abs})")
    s = SensitivitySolver(n=8, regime="A")
    mc = s.monte_carlo(sigma=1.0, sigma_t=0.02, n_sim=50)
    lines.append(f"MonteCarlo A n=8 sigma=1.0 sigmat=0.02 n50: "
                 f"mean={mc['mean']:.4f} std={mc['std']:.4f} "
                 f"(paper 0.56)")
    out = os.path.join(HERE, "_selfcheck.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("SELFCHECK_DONE ->", out)
