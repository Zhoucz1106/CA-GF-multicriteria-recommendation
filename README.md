# CA-GF 多维电影推荐复现与融合优化

复现 WWW 2025 论文 *Criteria-Aware Graph Filtering: Extremely Fast Yet Accurate Multi-Criteria Recommendation* 在 Yahoo!Movie 上的 Top-10 推荐，对比原版、相关性调整、固定幅度、完整改进四种融合权重，并完成第二轮分数融合实验。可在 CPU 上运行。

## 目录

- `附件A_复现实验代码/`：复现与消融的源码、依赖清单、作者原始工具与 Notebook。
- `附件B_对话及原始方案/`：实验对话记录与方案留档。

## 环境运行

需要 Python 3.13。

```bash
python3.13 -m venv .venv
./.venv/bin/python -m pip install -r 附件A_复现实验代码/requirements.txt
./.venv/bin/python 附件A_复现实验代码/对照实验.py
```

可选交叉核对需要 PyTorch：`./.venv/bin/python -m pip install -r 附件A_复现实验代码/核对作者依赖.txt`。

## 说明

- 五路预测、权重聚合、排序与评估的源码位于 `附件A_复现实验代码/`。
- 结果 CSV / JSON 与图表由脚本在本地运行后生成；作者原始 NPZ 数据未随仓库上传。
- 作者代码与 Notebook 沿用其 MIT 许可证（见 `作者原始文件/LICENSE`）。
