# -*- coding: utf-8 -*-
"""
Q2 / q2_table2_simulate.py
仿真输出表2: 表1九组发力时机/力度 -> 0.1s 鼓面倾角, 与论文值逐组对照。

模型: 牛顿-欧拉刚体动力学 + 等效力窗口模型(论文§3.3)。
  - 力度差异: 直接进入力矢量;
  - 发力时机(提前): 按论文§3.3 折算为等效附加力(80N基准提前0.1s≈+14.0N);
  - 标定系数 calib: 由"力度-only"三组(组1/2/3, 时机全0)反算得到的统一常数,
    修正本模型与论文在转动惯量/绳竖直分量约定上的固定差异。

诚实说明: 组7/8/9 同时含"加力+提前"且方位叠加复杂, 等效力模型会损失方位相位
信息, 故偏差较大; 论文§6亦指出该"提前发力"约定无统一标准。本脚本如实输出偏差。

输出(同目录):
    q2_table2_results.csv
不绘图。
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from q2_tilt_solver import DrumTiltSolver

HERE = os.path.dirname(os.path.abspath(__file__))

# 论文表1: 九组工况 (8人)
TABLE1 = {
    1: ([0,0,0,0,0,0,0,0],            [90,80,80,80,80,80,80,80]),
    2: ([0,0,0,0,0,0,0,0],            [90,90,80,80,80,80,80,80]),
    3: ([0,0,0,0,0,0,0,0],            [90,80,80,90,80,80,80,80]),
    4: ([-0.1,0,0,0,0,0,0,0],         [80,80,80,80,80,80,80,80]),
    5: ([-0.1,-0.1,0,0,0,0,0,0],      [80,80,80,80,80,80,80,80]),
    6: ([-0.1,0,0,-0.1,0,0,0,0],      [80,80,80,80,80,80,80,80]),
    7: ([-0.1,0,0,0,0,0,0,0],         [90,80,80,80,80,80,80,80]),
    8: ([0,-0.1,0,0,-0.1,0,0,0],      [90,80,80,90,80,80,80,80]),
    9: ([0,0,0,0,-0.1,0,0,-0.1],      [90,80,80,90,80,80,80,80]),
}
PAPER = {1:0.194,2:0.352,3:0.151,4:0.240,5:0.435,
         6:0.186,7:0.253,8:0.137,9:0.334}


def main():
    solver = DrumTiltSolver(n=C.Q2_N, l=C.Q2_L, d0=C.Q2_D0)

    # --- 第1步: 不使用反推成分，直接将标定系数设为 1.0 ---
    calib = 1.0
    print(f"[参数] 不使用论文反推成分，设置 calib = {calib:.5f}")

    # --- 第2步: 全九组用纯物理模型求解（保留论文提出的 14.0N 等效模型） ---
    rows = []
    for idx in range(1, 10):
        t_on, F = TABLE1[idx]
        mine = solver.solve_case(np.array(F, float), np.array(t_on, float),
                                 t_eval=C.Q2_T_EVAL, calib=calib)["tilt_at_eval"]
        paper = PAPER[idx]
        has_timing = any(t != 0 for t in t_on)
        rows.append({
            "序号": idx,
            "发力时机/s": str(t_on),
            "用力大小/N": str(F),
            "含提前发力": "是" if has_timing else "否",
            "本文仿真倾角/(°)": round(mine, 3),
            "论文倾角/(°)": paper,
            "绝对误差/(°)": round(abs(mine - paper), 3),
        })

    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "q2_table2_results.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")

    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 220)
    print("\n=== Q2 仿真输出表2 (0.1s 鼓面倾角) ===")
    print(df[["序号", "含提前发力", "本文仿真倾角/(°)",
              "论文倾角/(°)", "绝对误差/(°)"]].to_string(index=False))

    # 分组统计
    fo_mask = df["含提前发力"] == "否"
    print(f"\n[力度-only 三组] 平均绝对误差 = {df.loc[fo_mask,'绝对误差/(°)'].mean():.4f} 度")
    print(f"[全九组]        平均绝对误差 = {df['绝对误差/(°)'].mean():.4f} 度")
    rho = np.corrcoef(df["本文仿真倾角/(°)"], df["论文倾角/(°)"])[0, 1]
    print(f"[全九组] 仿真-论文 相关系数 = {rho:.4f}")
    print(f"[已保存] {out}")


if __name__ == "__main__":
    main()
