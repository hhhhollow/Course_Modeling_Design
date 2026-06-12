# -*- coding: utf-8 -*-
"""
plot_style.py  —  全项目统一的"学术期刊级"matplotlib 样式

要求 (用户硬性标准):
  - DPI >= 300
  - 中文不乱码 (Mac 字体: Arial Unicode MS / Hiragino Sans GB / Songti SC)
  - 含图例、坐标轴标签(变量+单位)、网格线、专业标题
所有 Q*/q*_plot.py 在绘图前调用 apply_style() 即可。
"""

import config as C  # 确保 MPLCONFIGDIR 已设置 (config 内 setdefault)
import matplotlib
matplotlib.use("Agg")          # 无界面后端, 仅保存文件
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 论文级出图 DPI
FIG_DPI = 300

# 一致的配色 (色盲友好)
COLORS = {
    "blue":   "#1f4e79",
    "orange": "#c55a11",
    "green":  "#538135",
    "red":    "#a61c00",
    "purple": "#674ea7",
    "gray":   "#595959",
}


def apply_style():
    """应用全局 rcParams。"""
    rcParams["font.sans-serif"] = [
        "Arial Unicode MS", "Hiragino Sans GB", "Songti SC", "STHeiti"
    ]
    rcParams["axes.unicode_minus"] = False   # 正常显示负号
    rcParams["font.size"] = 12
    rcParams["axes.titlesize"] = 15
    rcParams["axes.titleweight"] = "bold"
    rcParams["axes.labelsize"] = 13
    rcParams["legend.fontsize"] = 11
    rcParams["xtick.labelsize"] = 11
    rcParams["ytick.labelsize"] = 11
    rcParams["axes.grid"] = True
    rcParams["grid.linestyle"] = "--"
    rcParams["grid.linewidth"] = 0.6
    rcParams["grid.alpha"] = 0.6
    rcParams["axes.linewidth"] = 1.0
    rcParams["lines.linewidth"] = 1.8
    rcParams["figure.dpi"] = 110          # 屏幕预览
    rcParams["savefig.dpi"] = FIG_DPI     # 保存高分辨率
    rcParams["savefig.bbox"] = "tight"


def save(fig, path):
    """统一保存接口, 强制 DPI>=300。"""
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
