"""历史长度分组、配对区间、用户案例和课程报告插图。"""

import os

import numpy as np
import pandas as pd

from 推荐评估 import 汇总指标
from 读取评分 import 维度名称

分组名 = ("历史较少", "历史中等", "历史较多")
方法名 = {"A": "原版", "B": "相关性调整", "C": "固定幅度", "D": "完整改进"}
随机种子 = 2025
抽样次数 = 2000


def 历史分组(历史数):
    下界, 上界 = np.percentile(历史数, [25, 75])
    分组 = np.select([历史数 <= 下界, 历史数 <= 上界], 分组名[:2], default=分组名[2])
    return 分组, [float(下界), float(上界)]


def 分组汇总(逐方法指标, 分组, 有效):
    记录 = []
    for 组名 in ("全体", *分组名):
        成员 = np.ones_like(有效) if 组名 == "全体" else 分组 == 组名
        组内有效 = 成员 & 有效
        for 方法, 指标 in 逐方法指标.items():
            记录.append({
                "分组": 组名, "方法": 方法, "方案": 方法名[方法],
                "总人数": int(成员.sum()), "有效人数": int(组内有效.sum()),
                "排除人数": int((成员 & ~有效).sum()),
                **汇总指标(指标, 组内有效),
            })
    return pd.DataFrame(记录)


def 配对分析(逐方法指标, 分组, 有效):
    对照 = [
        ("全体", "D", "A", 有效),
        ("全体", "B", "A", 有效),
        ("全体", "C", "B", 有效),
        ("全体", "D", "C", 有效),
        ("历史较少", "D", "B", 有效 & (分组 == "历史较少")),
    ]
    记录 = []
    for 组名, 新法, 基准, 样本 in 对照:
        差值 = (逐方法指标[新法]["NDCG@10"] - 逐方法指标[基准]["NDCG@10"])[样本]
        记录.append({
            "分组": 组名, "对照": f"{新法}−{基准}", "人数": len(差值),
            "NDCG@10均值差": float(差值.mean()),
            "提升人数": int(np.count_nonzero(差值 > 1e-12)),
            "持平人数": int(np.count_nonzero(np.abs(差值) <= 1e-12)),
            "下降人数": int(np.count_nonzero(差值 < -1e-12)),
        })
        if 组名 == "历史较少":
            两组相对A = {
                方法: 逐方法指标[方法]["NDCG@10"][样本] - 逐方法指标["A"]["NDCG@10"][样本]
                for 方法 in ("B", "D")
            }
            记录[-1].update({
                f"{方法}相对A退化人数": int(np.count_nonzero(差 < -1e-12))
                for 方法, 差 in 两组相对A.items()
            })
    主差值 = (逐方法指标["D"]["NDCG@10"] - 逐方法指标["A"]["NDCG@10"])[有效]
    生成器 = np.random.default_rng(随机种子)
    重抽下标 = 生成器.integers(0, len(主差值), size=(抽样次数, len(主差值)))
    重抽均值 = 主差值[重抽下标].mean(axis=1)
    下限, 上限 = np.percentile(重抽均值, [2.5, 97.5])
    区间 = {
        "指标": "NDCG@10", "对照": "D−A", "随机种子": 随机种子,
        "重抽次数": 抽样次数, "用户数": len(主差值), "均值差": float(主差值.mean()),
        "95%下限": float(下限), "95%上限": float(上限),
    }
    return pd.DataFrame(记录), 区间


def 用户案例(训练, 正样本, 推荐, 指标, 权重, 相关, 历史数, 幅度, 分组):
    """优先展示历史较少且 Top-10 命中集合相同的用户。"""
    差值 = 指标["D"]["NDCG@10"] - 指标["A"]["NDCG@10"]
    用户行 = np.arange(len(历史数))[:, None]
    命中集合 = []
    for 方法 in ("A", "D"):
        推荐表 = 推荐[方法]
        命中编号 = np.where(正样本[用户行, 推荐表], 推荐表, -1)
        命中集合.append(np.sort(命中编号, axis=1))
    命中相同 = np.all(命中集合[0] == 命中集合[1], axis=1)

    案例 = []
    for 名称, 方向 in (("改善", 1), ("退化", -1)):
        候选 = np.flatnonzero(方向 * 差值 > 1e-12)
        if not 候选.size:
            continue
        for 条件 in (分组 == "历史较少", 命中相同):
            优选 = 候选[条件[候选]]
            if 优选.size:
                候选 = 优选
        中位差值 = np.median(差值[候选])
        用户 = int(候选[np.argmin(np.abs(差值[候选] - 中位差值))])
        电影编号 = 训练[0].getrow(用户).indices
        历史评分 = np.column_stack([
            评分.getrow(用户).toarray()[0, 电影编号].astype(int) for 评分 in 训练
        ])
        案例.append({
            "类型": 名称, "用户编号": 用户, "训练历史数量": int(历史数[用户]),
            "历史分组": str(分组[用户]), "平滑系数": float(幅度[用户]),
            "分项正相关": dict(zip(维度名称[1:], 相关[用户].tolist(), strict=True)),
            "训练评分": [
                {"电影编号": int(编号), **dict(zip(维度名称, 各项.tolist(), strict=True))}
                for 编号, 各项 in zip(电影编号, 历史评分, strict=True)
            ],
            "测试正例": np.flatnonzero(正样本[用户]).tolist(),
            "权重": {方法: 权重[方法][用户].tolist() for 方法 in 方法名},
            "NDCG@10差值": float(差值[用户]),
            "排序": {
                方法: [
                    {"名次": 名次, "电影编号": int(编号), "命中": bool(正样本[用户, 编号])}
                    for 名次, 编号 in enumerate(推荐[方法][用户], 1)
                ]
                for 方法 in ("A", "D")
            },
            "指标": {
                方法: {指标名: float(值[用户]) for 指标名, 值 in 指标[方法].items()}
                for 方法 in ("A", "D")
            },
        })
    return 案例


def 保存图表(分组结果, 案例, 图表目录, 缓存目录):
    os.environ.setdefault("MPLCONFIGDIR", str(缓存目录 / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    字体选项 = ["Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
    已安装 = {字体.name for 字体 in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        (字体 for 字体 in 字体选项 if 字体 in 已安装), "DejaVu Sans"
    )
    if plt.rcParams["font.family"] == ["Hiragino Sans GB"]:
        plt.rcParams["font.weight"] = "light"
    plt.rcParams["axes.unicode_minus"] = False
    图表目录.mkdir(parents=True, exist_ok=True)

    图, 轴 = plt.subplots(figsize=(11, 2.45), layout="constrained")
    轴.set(xlim=(0, 1), ylim=(0, 1))
    轴.axis("off")
    步骤 = [
        ("五张训练评分表", "总评与四个分项"),
        ("电影相似度", "叠表、度归一化"),
        ("五路预测", "各路独立过滤"),
        ("权重聚合", "原权重或分项重分配"),
        ("每人前十名", "屏蔽已评电影"),
    ]
    中心 = np.linspace(0.10, 0.90, len(步骤))
    for 位置, (标题, 说明) in zip(中心, 步骤, strict=True):
        轴.text(位置, 0.54, f"{标题}\n{说明}", ha="center", va="center", fontsize=11,
               linespacing=1.8, bbox={"boxstyle": "round,pad=0.64", "fc": "#EFF6FC",
                                    "ec": "#9DB9D0"})
    for 左, 右 in zip(中心[:-1], 中心[1:], strict=True):
        轴.annotate("", (右 - 0.088, 0.54), (左 + 0.088, 0.54),
                   arrowprops={"arrowstyle": "->", "color": "#526A80"})
    轴.annotate("训练评分 → 分项与总评的正相关、历史条数", (中心[3], 0.35), (中心[3], 0.04),
               ha="center", va="bottom", fontsize=10, color="#0B6C60",
               arrowprops={"arrowstyle": "->", "color": "#0B6C60"})
    图.savefig(图表目录 / "计算流程.png", dpi=200)
    plt.close(图)

    图, (绝对轴, 差值轴) = plt.subplots(2, 1, figsize=(9.5, 7.5), layout="constrained")
    横坐标 = np.arange(4)
    颜色 = ("#415E7E", "#D17643", "#8B70A6", "#0C8476")
    原版指标 = 分组结果[分组结果["方法"] == "A"]["NDCG@10"].to_numpy()
    for 序号, (方法, 颜色值) in enumerate(zip(方法名, 颜色, strict=True)):
        指标 = 分组结果[分组结果["方法"] == 方法]["NDCG@10"].to_numpy()
        标签 = f"{方法} {方法名[方法]}"
        绝对轴.scatter(横坐标 + (序号 - 1.5) * 0.12, 指标, s=58, color=颜色值, label=标签, zorder=3)
        if 方法 != "A":
            差值轴.scatter(横坐标 + (序号 - 2) * 0.15, (指标 - 原版指标) * 1000,
                         s=58, color=颜色值, zorder=3)
    for 轴 in (绝对轴, 差值轴):
        轴.set_xticks(横坐标, ["全体", *分组名])
        轴.set_xlim(-0.43, 3.43)
        轴.grid(axis="y", alpha=0.23)
        轴.spines[["top", "right"]].set_visible(False)
    绝对轴.set_ylabel("NDCG@10（标准折扣）")
    绝对轴.set_title("一、各历史分组的推荐表现", loc="left", pad=12)
    绝对轴.legend(ncol=4, frameon=False, loc="upper left")
    绝对轴.set_ylim(0.137, 0.237)
    差值轴.set_ylabel("相对 A 的 NDCG@10 差值（×1000）")
    差值轴.set_title("二、同组内改动权重带来的差值", loc="left", pad=12)
    差值轴.axhline(0, color=颜色[0], lw=1.3)
    图.savefig(图表目录 / "分组NDCG@10.png", dpi=200)
    plt.close(图)

    if 案例:
        图, 多轴 = plt.subplots(1, len(案例), figsize=(11, 4.5), squeeze=False, layout="constrained")
        上限 = max(max(单例["权重"][方法]) for 单例 in 案例 for 方法 in ("A", "D")) + 0.025
        for 轴, 单例 in zip(多轴[0], 案例, strict=True):
            横坐标 = np.arange(len(维度名称))
            轴.bar(横坐标 - 0.17, 单例["权重"]["A"], width=0.34, label="A 原版", color=颜色[0])
            轴.bar(横坐标 + 0.17, 单例["权重"]["D"], width=0.34, label="D 完整改进", color=颜色[3])
            轴.set_xticks(横坐标, 维度名称)
            轴.set_ylim(0, 上限)
            轴.set_ylabel("聚合权重")
            轴.set_title(f"{单例['类型']}案例 · 用户 {单例['用户编号']}", loc="left", pad=12)
            轴.grid(axis="y", alpha=0.23)
            轴.legend(frameon=False, loc="upper left")
        图.savefig(图表目录 / "案例权重变化.png", dpi=200)
        plt.close(图)
