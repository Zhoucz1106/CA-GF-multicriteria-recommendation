"""运行固定 Yahoo!Movie 划分上的 CA-GF 复现及权重消融。"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from 偏好权重 import 实验权重, 平滑参数
from 图过滤推荐 import 加权预测, 共享预测缓存, 过滤配置
from 推荐评估 import 指标名, 推荐前列, 正样本阈值, 汇总指标, 逐用户指标
from 结果分析 import 历史分组, 保存图表, 分组汇总, 用户案例, 配对分析
from 读取评分 import 维度名称, 读取划分, 项目目录

外部对照 = {
    "论文表3 CA-GF": (0.1224, 0.1765, 0.1476, 0.1608),
    "作者Notebook CA-GF": (0.1223, 0.1763, 0.1477, 0.1609),
    "论文表4 CA-GF-p": (None, 0.1760, None, None),
}


def 保存JSON(目录, 名称, 内容):
    (目录 / f"{名称}.json").write_text(
        json.dumps(内容, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def 保存表格(目录, 名称, 表):
    表.to_csv(目录 / f"{名称}.csv", index=False, encoding="utf-8-sig", float_format="%.12f")


def 作者口径表(加权, 等权):
    结果 = [
        {"来源": 名称, **dict(zip(指标名, 值, strict=True))}
        for 名称, 值 in 外部对照.items()
    ] + [
        {"来源": "本机 CA-GF", **加权},
        {"来源": "本机 CA-GF-p", **等权},
    ]
    差距 = []
    for 本地, 指标, 参照 in (
        ("本机 CA-GF", 加权, "论文表3 CA-GF"),
        ("本机 CA-GF", 加权, "作者Notebook CA-GF"),
        ("本机 CA-GF-p", 等权, "论文表4 CA-GF-p"),
    ):
        for 名称, 值 in zip(指标名, 外部对照[参照], strict=True):
            if 值 is not None:
                差 = 指标[名称] - 值
                差距.append({"方法": 本地, "参照": 参照, "指标": 名称,
                             "本机减参照": 差, "绝对差": abs(差)})
    return pd.DataFrame(结果), pd.DataFrame(差距)


def 运行(输出目录, 重算, 核对作者):
    开始 = perf_counter()
    输出目录.mkdir(parents=True, exist_ok=True)
    缓存目录 = 项目目录 / "缓存"
    训练, 测试, 审计 = 读取划分()
    训练摘要 = [文件["SHA256"] for 文件 in 审计["文件"] if 文件["划分"] == "训练"]
    已评 = np.logical_or.reduce([评分.toarray() > 0 for 评分 in 训练])
    正样本 = 测试[0].toarray() >= 正样本阈值
    正样本数 = 正样本.sum(axis=1)
    有效 = 正样本数 > 0

    预测开始 = perf_counter()
    五路分数, 缓存文件, 命中缓存 = 共享预测缓存(训练, 训练摘要, 缓存目录, 重算)
    预测耗时 = perf_counter() - 预测开始
    方法权重, 相关, 历史数, 幅度, 固定幅度 = 实验权重(训练)
    分组, 边界 = 历史分组(历史数)

    推荐 = {
        方法: 推荐前列(加权预测(五路分数, 权重), 已评)
        for 方法, 权重 in 方法权重.items()
    }
    推荐["CA-GF-p"] = 推荐前列(五路分数.sum(axis=0, dtype=np.float64), 已评)
    等权 = np.full_like(方法权重["A"], 1 / 五路分数.shape[0])
    np.testing.assert_array_equal(推荐["CA-GF-p"], 推荐前列(加权预测(五路分数, 等权), 已评))
    for 排名 in 推荐.values():
        if np.take_along_axis(已评, 排名, axis=1).any():
            raise ValueError("推荐列表含训练已评电影")

    作者版逐用户 = {
        方法: 逐用户指标(推荐[方法], 正样本, 作者折扣=True) for 方法 in ("A", "CA-GF-p")
    }
    复现指标 = {方法: 汇总指标(逐人, 有效) for 方法, 逐人 in 作者版逐用户.items()}
    复现表, 复现差值 = 作者口径表(复现指标["A"], 复现指标["CA-GF-p"])
    逐方法指标 = {方法: 逐用户指标(推荐[方法], 正样本) for 方法 in 方法权重}
    分组结果 = 分组汇总(逐方法指标, 分组, 有效)
    对照表, 区间 = 配对分析(逐方法指标, 分组, 有效)
    案例 = 用户案例(训练, 正样本, 推荐, 逐方法指标, 方法权重, 相关, 历史数, 幅度, 分组)

    作者验算 = None
    if 核对作者:
        from 核对作者实现 import 对照Notebook
        作者验算 = 对照Notebook(训练, 测试[0], 五路分数, 方法权重["A"], 推荐, 复现指标)
        保存JSON(输出目录, "作者原函数核对", 作者验算)

    用户通用 = {
        "用户编号": np.arange(len(历史数)), "训练历史数量": 历史数, "历史组": 分组,
        "测试正例数": 正样本数, "纳入宏平均": 有效,
    }
    保存表格(输出目录, "逐用户推荐与指标", pd.concat([
        pd.DataFrame({
            **用户通用, "方法": 方法,
            **{f"第{列 + 1}名电影": 名次[:, 列] for 列 in range(名次.shape[1])},
            **{f"标准_{名称}": 值 for 名称, 值 in 逐方法指标.get(方法, {}).items()},
            **{f"作者_{名称}": 值 for 名称, 值 in 作者版逐用户.get(方法, {}).items()},
        })
        for 方法, 名次 in 推荐.items()
    ], ignore_index=True))
    保存表格(输出目录, "逐用户权重", pd.DataFrame({
        **用户通用, "个人平滑系数": 幅度, "固定平滑系数": 固定幅度,
        **{f"{名称}正相关": 相关[:, 列] for 列, 名称 in enumerate(维度名称[1:])},
        **{
            f"{方法}_{名称}": 权重[:, 列] for 方法, 权重 in 方法权重.items()
            for 列, 名称 in enumerate(维度名称)
        },
    }))
    保存表格(输出目录, "数据文件清单", pd.DataFrame(审计["文件"]))
    保存表格(输出目录, "复现结果_作者口径", 复现表)
    保存表格(输出目录, "复现差值", 复现差值)
    保存表格(输出目录, "消融总体与分组_标准口径", 分组结果)
    保存表格(输出目录, "配对对照", 对照表)
    保存JSON(输出目录, "数据审计", 审计)
    保存JSON(输出目录, "配对重抽样区间", 区间)
    保存JSON(输出目录, "用户案例", 案例)
    保存图表(分组结果, 案例, 输出目录 / "图表", 缓存目录)

    保存JSON(输出目录, "运行记录", {
        "Python": platform.python_version(),
        "系统": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "架构": platform.machine(), "设备": "CPU",
        "依赖": {名称: version(名称) for 名称 in ("numpy", "scipy", "pandas", "matplotlib")},
        "作者提交": 审计["作者提交"], "过滤配置": 过滤配置, "正样本阈值": 正样本阈值,
        "测试正样本数": int(正样本数.sum()), "有效人数": int(有效.sum()),
        "排除人数": int((~有效).sum()),
        "训练历史分位数": {"P25": 边界[0], "P75": 边界[1]},
        "分组规则": "历史较少 n≤P25，历史中等 P25<n≤P75，历史较多 n>P75",
        "平滑参数": 平滑参数, "固定平滑系数": 固定幅度,
        "作者原函数核对": 作者验算 is not None,
        "并列规则": "分数精确相同按 0 基电影编号升序",
        "缓存文件": 缓存文件.name, "命中缓存": 命中缓存,
        "预测或缓存读取秒数": round(预测耗时, 4),
        "总运行秒数": round(perf_counter() - 开始, 4),
    })
    print(f"{有效.sum()} 位用户进入评估，排除 {(~有效).sum()} 位。")
    print(复现表.to_string(index=False, float_format=lambda 值: f"{值:.6f}"))
    print(分组结果[分组结果["分组"] == "全体"].to_string(index=False,
                                                  float_format=lambda 值: f"{值:.6f}"))
    print(f"D−A NDCG@10 = {区间['均值差']:+.8f}，95% 区间 "
          f"[{区间['95%下限']:+.8f}, {区间['95%上限']:+.8f}]")
    print(f"结果已保存至 {输出目录}")


if __name__ == "__main__":
    命令行 = argparse.ArgumentParser(description=__doc__)
    命令行.add_argument("--重算", action="store_true", help="忽略缓存并重新计算五路预测")
    命令行.add_argument("--核对作者", action="store_true", help="额外用 PyTorch 调用未改动的作者函数")
    命令行.add_argument("--输出目录", type=Path, default=项目目录 / "结果", help="结果文件保存位置")
    参数 = 命令行.parse_args()
    运行(参数.输出目录, 参数.重算, 参数.核对作者)
