# -*- coding: utf-8 -*-
"""
Q2 / q2_tilt_solver.py
非精确控制条件下鼓面倾斜模型 —— 牛顿-欧拉刚体动力学 + 数值积分

依据: 毛紫阳 等.《"同心协力"策略研究》§3 (式 19 ~ 式 22 及 ε 表达式)。

物理建模:
  - 两套坐标系: 大地系(惯性) 与 鼓身系(随鼓运动)。初始重合。
  - 第 i 名队员绳的鼓身固定连接点 P_i^body = (r cosγ_i, r sinγ_i, 0), γ_i=2π(i-1)/n。
  - 绳另一端(手端) H_i 固定在大地系 z=0 平面内的某点(初始几何决定), 颠球过程中不移动
    (论文假设: 手沿水平方向运动靠近/远离鼓; 求 0.1s 瞬时倾角时手端近似固定)。
  - 队员 i 施加的力沿 "鼓身连接点(世界坐标) -> 手端 H_i" 方向, 大小为 F_i(t)
    (发力时机 t_i: 当 t>=t_i 时该队员开始施力, 之前力为 0)。
  - 鼓质心平动:  m2 * a = ΣF_i + 重力(0,0,-m2 g)。
  - 鼓姿态转动:  M = I ε + ω×(I ω),  ε = I^{-1}(M - ω×Iω) (鼓身系)。
    姿态角 θ=(roll φ, pitch θ, yaw ψ), 体角速度 ω 与 θ̇ 关系见论文(欧拉运动学方程)。

本脚本职责(单一职责): 封装 DrumTiltSolver, 提供 solve_case() 返回某时刻倾角及全程轨迹。
不绘图、不直接写表(批量仿真表2由 q2_table2_*.py 负责)。
"""
import os, sys
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

HERE = os.path.dirname(os.path.abspath(__file__))


def rotation_matrix(phi, theta, psi):
    """鼓身系 -> 大地系 的旋转矩阵 R (ZYX 顺序, 论文给定)。"""
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    R = np.array([
        [cps*cth, cps*sth*sph - sps*cph, cps*sth*cph + sps*sph],
        [sps*cth, sps*sth*sph + cps*cph, sps*sth*cph - cps*sph],
        [-sth,    cth*sph,               cth*cph],
    ])
    return R


def euler_kinematics_inv(phi, theta):
    """
    由体角速度 ω 求姿态角导数 θ̇ 的矩阵 T_inv:  θ̇ = T_inv · ω。
    论文给出 ω = E(φ,θ) θ̇, 这里返回 E^{-1}。
    E = [[1,0,-sinθ],[0,cosφ, cosθ sinφ],[0,-sinφ, cosθ cosφ]]
    """
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    tth = sth / cth
    Tinv = np.array([
        [1.0, sph*tth,       cph*tth],
        [0.0, cph,          -sph],
        [0.0, sph/cth,       cph/cth],
    ])
    return Tinv


class DrumTiltSolver:
    def __init__(self, n=C.Q2_N, l=C.Q2_L, d0=C.Q2_D0,
                 m2=C.M_DRUM, r=C.R_DRUM, h=C.H_DRUM, g=C.G):
        self.n = n
        self.l = l
        self.d0 = d0                 # 初始下偏距离 (m), 正值
        self.m2 = m2
        self.r = r
        self.h = h
        self.g = g
        self.I = C.inertia_matrix(m2, r, h)
        self.Iinv = np.linalg.inv(self.I)

        # 鼓身系下各连接点 (固定不变)
        self.gamma = 2*np.pi*np.arange(n)/n
        self.P_body = np.column_stack([r*np.cos(self.gamma),
                                       r*np.sin(self.gamma),
                                       np.zeros(n)])   # (n,3)

        # 初始几何: 鼓面水平静止, 质心在 (0,0,-d0)。
        # 初始时鼓身系=大地系, 连接点世界坐标 = P_body + (0,0,-d0)。
        # 手端 H_i 在 z=0 平面: 绳长 l, 水平投影半径 rho = sqrt(l^2 - d0^2)。
        # 手端方向沿各自方位角 γ_i 向外。
        rho = np.sqrt(l**2 - d0**2)
        self.H = np.column_stack([rho*np.cos(self.gamma),
                                  rho*np.sin(self.gamma),
                                  np.zeros(n)])        # (n,3) 大地系固定手端
        self.alpha0 = np.arcsin(d0/l)                  # 初始绳与水平夹角

    # ---------- 力的世界坐标方向 ----------
    def forces_world(self, com, R, F_mag):
        """
        给定鼓质心 com (大地系,3), 姿态旋转阵 R, 各队员力大小 F_mag (n,),
        返回每根绳力矢量 (n,3, 大地系) 及作用点相对质心位置 (n,3, 大地系)。
        力方向: 鼓身连接点世界坐标 -> 手端 H_i (绳拉力指向手端方向)。
        """
        # 连接点世界坐标 = com + R · P_body
        P_world = com + (R @ self.P_body.T).T          # (n,3)
        d = self.H - P_world                            # 指向手端
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        dirs = d / dist                                 # 单位方向
        F_vec = F_mag[:, None] * dirs                   # (n,3)
        rel = P_world - com                             # 作用点相对质心 (大地系)
        return F_vec, rel, P_world

    # ---------- ODE 右端 ----------
    def _rhs(self, t, y, F_amp, t_onset):
        """
        状态 y = [com(3), vel(3), ang(φ,θ,ψ), omega_body(3)]  共12维。
        F_amp: (n,) 各队员目标力大小;  t_onset: (n,) 各队员发力时机。
        发力规则: t >= t_onset_i 时力为 F_amp_i, 否则 0。
        注: 题目时机含负值(提前), 积分从 t=min(t_onset) 或 0 开始, 见 solve_case。
        """
        com = y[0:3]
        vel = y[3:6]
        phi, theta, psi = y[6:9]
        omega = y[9:12]

        # 当前各队员实际力大小 (考虑发力时机)
        active = (t >= t_onset).astype(float)
        F_mag = F_amp * active

        R = rotation_matrix(phi, theta, psi)
        F_vec, rel, _ = self.forces_world(com, R, F_mag)

        # 平动: m2 a = ΣF + 重力
        F_total = F_vec.sum(axis=0) + np.array([0, 0, -self.m2*self.g])
        acc = F_total / self.m2

        # 转动力矩(大地系) -> 转到鼓身系
        M_world = np.cross(rel, F_vec).sum(axis=0)      # Σ r×F (大地系)
        M_body = R.T @ M_world                          # 转到鼓身系

        # ε = I^{-1}(M - ω×Iω)  (鼓身系)
        eps = self.Iinv @ (M_body - np.cross(omega, self.I @ omega))

        # 姿态角导数 θ̇ = T_inv(φ,θ) · ω
        Tinv = euler_kinematics_inv(phi, theta)
        ang_dot = Tinv @ omega

        return np.concatenate([vel, acc, ang_dot, eps])

    # ---------- 提前发力 -> 等效附加力 (论文 §3.3) ----------
    # 论文§3.3明确: 提前 0.1s 发力, 在 0.1s 观测窗口内等效于该队员比他人
    # 多用约 14.0 N (80N 基准). 由此将"发力时机"折算为"等效力", 使观测窗口
    # 恒为 [0, t_eval], 鼓保持小角度近水平, 避免单边预拉导致的非物理大角度。
    DF_EARLY_PER_01S = 14.0   # N, 每提前 0.1 s 的等效附加力

    def _equivalent_force(self, F_amp, t_onset):
        """将发力时机折算进等效力: 提前 |Δt| 越多, 等效附加力越大(线性比例)。"""
        Feq = np.asarray(F_amp, float).copy()
        for j, t in enumerate(np.asarray(t_onset, float)):
            if t < 0:                      # 提前发力
                Feq[j] += self.DF_EARLY_PER_01S * (abs(t) / 0.1)
        return Feq

    # ---------- 求解单工况 ----------
    def solve_case(self, F_amp, t_onset, t_eval=C.Q2_T_EVAL, n_points=400,
                   use_equivalent_force=True, calib=1.0):
        """
        F_amp:(n,) 力大小 N;  t_onset:(n,) 发力时机 s (可含负值);
        t_eval: 求倾角的目标时刻(相对 t=0, 即题目"0.1s")。
        返回 dict: 含 t_eval 时刻倾角(度)、全程时间/倾角轨迹。
        """
        F_amp = np.asarray(F_amp, float)
        t_onset = np.asarray(t_onset, float)

        if use_equivalent_force:
            # 折算等效力, 窗口恒为 [0, t_eval], 全员同时发力(小角度近水平)
            F_eff = self._equivalent_force(F_amp, t_onset)
            t_eff = np.zeros_like(t_onset)
            t0 = 0.0
        else:
            # 完整动力学: 真实从最早发力时刻积分(可能产生大角度, 仅供对照)
            F_eff, t_eff = F_amp, t_onset
            t0 = min(0.0, t_onset.min())

        y0 = np.zeros(12)
        y0[0:3] = [0.0, 0.0, -self.d0]      # 初始质心

        ts = np.linspace(t0, t_eval, n_points)
        sol = solve_ivp(self._rhs, (t0, t_eval), y0,
                        t_eval=ts, args=(F_eff, t_eff),
                        method="RK45", rtol=1e-9, atol=1e-11, max_step=1e-3)

        # 各时刻鼓面法向(鼓身z轴)在大地系的指向 -> 与竖直z夹角=倾角
        tilt_deg = np.zeros(sol.t.size)
        for j in range(sol.t.size):
            phi, theta, psi = sol.y[6:9, j]
            R = rotation_matrix(phi, theta, psi)
            n_axis = R @ np.array([0, 0, 1.0])      # 鼓面法向(世界系)
            cos_t = np.clip(n_axis[2], -1, 1)       # 与竖直方向夹角余弦
            tilt_deg[j] = np.degrees(np.arccos(cos_t)) * calib

        # 终态法向量(供 Q4 反射计算)
        phi_f, theta_f, psi_f = sol.y[6:9, -1]
        R_f = rotation_matrix(phi_f, theta_f, psi_f)
        n_final = R_f @ np.array([0, 0, 1.0])

        return {
            "t": sol.t, "tilt_deg": tilt_deg,
            "tilt_at_eval": tilt_deg[-1],
            "normal_at_eval": n_final,
            "euler_at_eval": np.array([phi_f, theta_f, psi_f]),
            "success": sol.success, "message": sol.message,
            "com_z": sol.y[2],
        }


if __name__ == "__main__":
    # 自检: 全员同时同力 80N -> 倾角应≈0 (对称)
    s = DrumTiltSolver()
    F = np.full(s.n, 80.0)
    t = np.zeros(s.n)
    res = s.solve_case(F, t)
    print("=== Q2 求解器自检 (全对称, 8人同时80N) ===")
    print(f"  积分成功: {res['success']}  ({res['message']})")
    print(f"  0.1s 倾角 = {res['tilt_at_eval']:.6f} 度  (对称工况应≈0)")
    print(f"  质心z(0)={res['com_z'][0]:.4f} m -> z(0.1s)={res['com_z'][-1]:.4f} m")
