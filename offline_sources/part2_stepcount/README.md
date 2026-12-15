# Part 2 · StepCountJITAI（与 Part 1 分开）

这个目录只放 Part 2 的内容，有自己的虚拟环境、配置和输出；不使用也不改动 Part 1 的代码、模型、结果和 `.venv`。

## 当前进度：S1 已完成

S1 = 官方 StepCountJITAI 环境的运行复现与动力学核查。**不是论文结果复现，没有训练 RL，没有比较策略，没有接 WESAD、Part 1 模型或硬件，没有改编成减压任务。**

- 规范：`docs/S1_SPEC.md`；上游版本、许可与依赖：`docs/UPSTREAM.md`；配置：`configs/s1.json`
- 正式结果：`outputs/s1/20261203T133825/`（先看 `REPORT.md`，再看 `logs/steps_paper_appendix_c_deterministic.csv` 和 `figures/`）

## 运行（在项目根目录）

```bash
# 首次：建立独立环境并获取官方源码的固定提交（已存在则跳过）
/usr/bin/python3 -m venv part2_stepcount/.venv
part2_stepcount/.venv/bin/pip install -r part2_stepcount/requirements.txt
sh part2_stepcount/scripts/fetch_upstream.sh

# S1：运行五条预定轨迹并核查（约 10 秒），输出到 part2_stepcount/outputs/s1/<运行编号>/
part2_stepcount/.venv/bin/python part2_stepcount/scripts/s1_run.py

# 单元测试
part2_stepcount/.venv/bin/python -m pytest -q part2_stepcount/tests
```

## 目录

| 路径 | 内容 |
|---|---|
| `upstream/StepCountJITAI/` | 官方源码的完整克隆（固定提交，原样保留，不进入本项目版本库） |
| `upstream/SHA256SUMS` | 上游文件校验值 |
| `src/s1_stepcount/upstream.py` | 核对并导入上游 |
| `src/s1_stepcount/recorder.py` | 按预定动作序列驱动环境、逐步记录（在环境外面适配，不改上游） |
| `src/s1_stepcount/reference.py` | 按论文附录 C 独立写的参考计算，用来核对环境 |
| `scripts/s1_run.py` | S1 入口：运行、核查、画图、写报告 |
| `scripts/fetch_upstream.sh` | 按固定提交获取上游并核对校验值 |
| `tests/test_s1.py` | 单元测试 |

## S2 已完成：训练接口兼容 + 四种策略的基线比较

S2 = 在 S1 核查过的固定版本环境上加一层外部适配器，比较不提醒、随机、Contextual Thompson Sampling、DQN。
**这是算法比较基线：不是新算法，不是减压效果或真人干预验证，也不是论文数值的复现。** 完整状态（C、H、D）对策略公开。

- 规范：`docs/S2_SPEC.md`；配置：`configs/s2.json`；依赖：`requirements_s2.txt`（锁定清单 `requirements_s2.lock.txt`）
- 正式结果：`outputs/s2/20261203T150328_formal/`（先看 `REPORT.md` 与 `INTERPRETATION.md`，再看 `figures/`）
- S2 用自己的环境 `s2_env/.venv`、自己的源码 `src/s2_stepcount/`、测试 `tests_s2/`；S1 的代码、测试、配置、结果和 `.venv` 没有改动，上游源码没有改动。

```bash
# 首次：建立 S2 的独立环境（PyTorch、Stable-Baselines3）
/usr/bin/python3 -m venv part2_stepcount/s2_env/.venv
part2_stepcount/s2_env/.venv/bin/pip install -r part2_stepcount/requirements_s2.lock.txt

part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py preflight   # 只做训练前的兼容与正确性检查（约 5 秒）
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py dev         # 小型开发运行（约 15 秒）
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s2_run.py formal      # 正式矩阵（约 6 分钟，CPU）
part2_stepcount/s2_env/.venv/bin/python -m pytest -q part2_stepcount/tests_s2         # 20 个单元测试
```

| 路径 | 内容 |
|---|---|
| `src/s2_stepcount/adapter.py` | 接口兼容层（float32 观测、公开时钟、`reset(seed=)`、结束语义、错误处理） |
| `src/s2_stepcount/views.py` | 共同输入特征、奖励缩放、逐步日志 |
| `src/s2_stepcount/policies.py` | 不提醒、随机、线性 Thompson Sampling、DQN 贪心 |
| `src/s2_stepcount/runner.py` | 训练、评估循环与配对统计 |
| `scripts/s2_run.py` | S2 入口 |
| `scripts/s2_protect.py` | 记录与核对已有文件的校验值 |

## S3A 情境观测误差实验完成

S3A = 状态转移、动作、奖励都不变，只改变策略拿到的情境信息（真实情境 C，或上游的模拟情境概率 P，sigma = 0.2 / 0.4 / 0.8）。
**模拟器里的算法行为实验；P 不是 WESAD 分数或真实压力概率；不是减压效果或真人干预的证据。** S2 的结果在设计前已被查看。

- 规格：`docs/S3A_SPEC.md`；配置：`configs/s3a.json`；源码：`src/s3_stepcount/`；测试：`tests_s3a/`
- 正式结果：`outputs/s3a/20261203T162752_formal/`（`REPORT.md`、`INTERPRETATION.md`、`STAGE1_INPUT_AUDIT.md`、`STAGE2_GATE.md`、`STAGE4_TRAINING.md`）；开发运行：`outputs/s3a/20261203T162718_dev/STAGE3_DEV.md`
- 使用 S2 的环境 `s2_env/.venv`（未升级、未新增依赖）；S1、S2、上游源码没有改动。

```bash
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py gate      # 阶段 1–2：输入审查与门槛检查（约 35 秒）
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py dev       # 阶段 1–3：再加小型开发运行（约 50 秒）
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3a_run.py formal    # 阶段 1、2、4、5：正式矩阵（约 11 分钟，四个条件并行）
part2_stepcount/s2_env/.venv/bin/python -m pytest -q part2_stepcount/tests_s3a       # 7 个单元测试
```

## S3B 内部状态观测消融实验完成

S3B = 模拟器不变，只逐步减少策略能看到的内部状态：`[P, H, D, τ, P·H]` → `[P, H, τ, P·H]`（隐藏 D）→ `[P, τ]`（隐藏 H 和 D）。全部用 S3A 的中等噪声（sigma 0.4）。
**现有策略在信息受限时的表现实验；不是新算法验证，不是真人干预效果验证。** S2、S3A 的结果在设计前已被查看。

- 规格：`docs/S3B_SPEC.md`；配置：`configs/s3b.json`；源码：`src/s3b_stepcount/`；测试：`tests_s3b/`
- 正式结果：`outputs/s3b/20261203T191941_formal/`（`REPORT.md`、`INTERPRETATION.md`、`DECISION.md`、`STAGE1_INPUT_AUDIT.md`、`STAGE2_GATE.md`、`STAGE4_TRAINING.md`）；开发运行：`outputs/s3b/20261203T191902_dev/STAGE3_DEV.md`
- 使用 S2 的环境 `s2_env/.venv`（未升级、未新增依赖）；S1、S2、S3A、上游源码没有改动。

```bash
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py gate      # 阶段 1–2（约 1 分钟）
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py dev       # 阶段 1–3（约 1 分半）
part2_stepcount/s2_env/.venv/bin/python part2_stepcount/scripts/s3b_run.py formal    # 阶段 1、2、4、5（约 9 分钟，三个条件并行）
part2_stepcount/s2_env/.venv/bin/python -m pytest -q part2_stepcount/tests_s3b       # 8 个单元测试
```
