# 上游版本与依赖记录（StepCountJITAI）

记录时间：2026-12-03。核对脚本：`part2_stepcount/scripts/fetch_upstream.sh`；每次运行 `s1_run.py` 时也会重新核对（检查项 `upstream_is_the_pinned_unmodified_commit`）。

## 源码

| 项目 | 内容 |
|---|---|
| 仓库 | https://github.com/reml-lab/StepCountJITAI |
| 提交 | `1a31610d701e2db1fa4e0ca5221f355c5b2b409e`（2025-01-13，分支 main 的最新提交，提交说明「update code」） |
| 本地位置 | `part2_stepcount/upstream/StepCountJITAI/`（完整克隆，工作区无任何改动；没有补丁） |
| 环境代码 | `StepCountJITAI/envs.py`（391 行，唯一的实现文件） |
| 文件校验值 | `part2_stepcount/upstream/SHA256SUMS`（上游全部 8 个受版本管理的文件）；其中 5 个也写在 `configs/s1.json` 里 |
| 论文 | Karine & Marlin, *StepCountJITAI: simulation environment for RL with application to physical activity adaptive intervention*, NeurIPS 2024 Workshop on Behavioral ML，arXiv:2411.00336；本地 `/path/to/home/Desktop/StepCountJITAI.pdf` |

`envs.py` 的 SHA-256：`9751725e120ed50b848f7b0dcfae436150ac60a58da70c35c3d3f11dd2621d2a`。

## 许可

- GitHub 仓库里**没有 LICENSE 文件**，GitHub API 的 `license` 字段为空。
- PyPI 上有同名包 `StepCountJITAI 0.0.1`（quickstart 用 `pip install StepCountJITAI` 安装），其元数据声明 `License :: OSI Approved :: MIT License`。
  本轮用的是 GitHub 的固定提交，没有下载 PyPI 包；**两者是否是同一份代码没有核对**。
- 处理：源码克隆只留在本机，用 `part2_stepcount/.gitignore` 排除，不进入本项目的版本库；本项目自己的代码不复制上游的实现
  （`src/s1_stepcount/reference.py` 是按论文附录 C 的方程独立写的参考计算）。对外分发或改编之前，应先向作者确认许可。

## 依赖

独立环境 `part2_stepcount/.venv`（Python 3.9.6，由 `/usr/bin/python3 -m venv` 建立）。**没有改动 Part 1 的 `.venv` 或其 `requirements.txt`。**

| 包 | 版本 | 依据 |
|---|---|---|
| gymnasium | 1.0.0 | 上游 `requirements.txt` 只写了 `gymnasium`（未定版本）；quickstart 在 Colab 上的输出显示装的是 1.0.0 |
| numpy | 1.26.4 | quickstart 的 Colab 输出中可见 |
| scipy | 1.13.1 | `envs.py` 用到 `scipy.stats.norm`，上游未列出；取支持 Python 3.9 的版本 |
| scikit-learn | 1.6.1 | `envs.py` 用到 `OneHotEncoder`（仅当 `b_add_time_inhomogeneous=True`，本轮未用到），上游未列出 |
| matplotlib | 3.9.4 | 只用于本项目画图 |
| pytest | 8.4.2 | 只用于本项目的测试 |

完整清单见每次运行目录下的 `pip_freeze.txt`。quickstart 是在 Python 3.10 上运行的；本机只有 3.9.6，上游代码在 3.9 下可以直接导入运行，没有遇到需要改代码的兼容问题。
`pypdf` 曾临时装入这个环境用来读论文 PDF，读完已卸载，不是运行所需。

## 兼容性记录

- 上游在导入时执行 `warnings.filterwarnings("ignore", category=DeprecationWarning)`（全局屏蔽弃用警告）；随机版里 `float(rng.uniform(..., size=1))` 这种写法在 numpy 1.25 以后已被弃用，目前仍可运行。
- 构造参数名含希腊字母。源码中的 `µs` 写的是 U+00B5（微符号），Python 把标识符按 NFKC 规范化后的真实参数名是 `μs`（U+03BC）。
  直接写关键字参数没有问题；用字典加 `**` 传参时必须用规范化后的名字。本项目的适配代码在传参前做这一步规范化，不改变任何取值。
- 没有给上游打任何补丁。

## 实际使用的环境配置

见 `configs/s1.json` 的 `env_configs`（所有构造参数都显式写出，不依赖默认值），以及每次运行报告第 1 节中上游自己打印的配置串。
