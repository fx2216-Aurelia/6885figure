# 第一轮执行报告与交接审计

## 阶段1：来源、接口和保护核对

复核 S3A 的 `P_medium_noise`（sigma=0.4、51步、原四动作和原奖励），确认五个冻结 B checkpoint 输入为 `[P,L,H,D,tau]`、`L=1[P>0.5]`。额外测量沿用同一情境下的高斯观测假设，更新公式与环境后验一致。上游 commit 与工作区校验通过。第一轮设计审计及开始时的 Git 状态、保护文件哈希保存在 `outputs/20261212T2248_same_step_measurement_design/`。

## 阶段2：冻结配置

本轮使用 epsilon=1e-6：先将先验 P 裁剪到 `[epsilon,1-epsilon]` 再计算 logit；更新后对稳定 sigmoid 输出再裁剪，然后转换为 float32。裁剪前后分别计数。正式组只有无额外读数 A 与同一步额外读数 B；两个分支使用同一快照、同一环境随机流，B 的额外读数使用独立随机流。配置为 `configs/round1_same_step_measurement_frozen.json`，正式 seed manifest 在输出目录。

第二轮草案只记录候选设计，没有运行：所有允许加测的方法组 F/U/V 均从零起算决策序号0（第1步）起有资格请求测量；N 仍是不加测参考组。P 邻域阈值、固定时点后续安排、V 阈值和评估预算都等待第一轮结果审阅后确认。草案配置为 `configs/round2_measurement_budget_design_draft.json`。

## 阶段3：实现与输入输出

新 runner 为 `scripts/run_round1_same_step.py`，复用 `s3a_wait_for_reading` 的快照、精确恢复和参考回合工具，不改 S3A 上游环境或冻结模型。输入来自冻结 B 模型及 S3A 快照；额外读数仅用于当前 B 分支观测。输出包含参考轨迹、147个保留快照、每个快照20个 A/B 配对未来、逐步 gzip 日志、配对/快照/checkpoint 汇总和裁剪审计。

## 阶段4：smoke 检查

最终运行的 smoke 全部通过：五维输入顺序与 dtype、精确快照恢复、贝叶斯手算、先验/后验边界裁剪、同一 C 下独立读数流，以及同首步动作时两分支后续轨迹完全相同。冻结检查点形状和动作数正确。smoke 专用种子为 1400000018–1400000020；正式评估只在 smoke 通过后启动。

成功运行的 `smoke_checks.json` 中，`dedicated_read_seed` 字段曾因变量名遮蔽而序列化成 callable 标记，而不是数字。实际代码采样使用的是 `smoke_read_seed=1400000020`，该 seed 同时写在 `smoke_seeds`，独立重放读数一致，且 smoke 检查通过。运行后已修正 runner 的该审计字段；因此 `runtime_manifest.json` 的 runner SHA256 是正式运行时版本，当前脚本 SHA256 与它因这项纯日志修正略有不同。该修正没有影响正式动作、随机流或回报数据。

## 阶段5：正式配对回放

正式 run-id：`20261212T2000_same_step_measurement_r1_retry5`。每个冻结 checkpoint 30个参考回合，目标时点各10个；有3个目标快照因回合提前结束未到达，未替换。最终保留147个快照、2940个配对未来、5880条分支轨迹。五个 checkpoint 是统计单位；每个 checkpoint 先在快照和未来内平均。

主要结果为 B−A 原始累计模拟步数：均值 **+3.332**，描述性95%配对 t 区间 **[-1.707, 8.371]**，df=4，区间跨零，证据不足以判断额外读数提高回报。五个 checkpoint 的差分别为 -0.650、+4.432、+8.835、-0.726、+4.769。B 平均每个快照多发约0.049条消息；其提前退出率差均值约 -0.0024，区间也跨零。定制匹配率 A=0.9580，B=0.9591。

裁剪计数：logit 前先验 P **0/2940**；后验 sigmoid 后 P′ **39/2940（1.3265%）**。smoke 的极端边界用例不计入正式计数。

## 阶段6：种子与保护审计

初始正式 seed block 因实现缺陷只完成参考轨迹、没有启动配对矩阵，保存在失败目录并未覆盖。最终 retry4 seed manifest 共6153个唯一值，包含三枚 smoke seed、150枚参考 seed、3000枚未来环境 seed、3000枚加测读数 seed。重试时对仓库中的 JSON/CSV/JSONL/Markdown/Python/YAML/TXT 数字候选做历史扫描（文件上限5 MB，并排除本实验目录与工具缓存）：扫描到33151个候选值、1247个来源文件，无与本次6153值重叠，也无不可读来源。之前设计阶段另有更早的种子扫描记录（41057个值/770个文件）；两份扫描的文件类型和筛选范围不同，不应把扫描计数视为相同口径。

成功运行的保护审计显示28个受保护文件无变化、无缺失；Git index 和 staged patch SHA256 未变。原有 staged `.idea` 内容及工作区状态保留，未自动 stage、commit 或 push。上游工作区干净。没有训练或更新任何模型。

## 失败尝试保留

以下目录均保留，均未被当成成功结果：

- `outputs/20261212T1845_same_step_measurement_r1/`：错误调用快照恢复接口，smoke 前失败。
- `outputs/20261212T1850_same_step_measurement_r1_retry1/`：错误调用 RNG 哈希接口，smoke 前失败。
- `outputs/20261212T1905_same_step_measurement_r1_retry2/`：两个 smoke 断言类型/float32 边界不合适；未开始正式矩阵。
- `outputs/20261212T1920_same_step_measurement_r1_retry3/`：smoke 通过；正式参考轨迹和147个快照生成、精确恢复通过，但种子函数被同名局部变量遮蔽，配对未来矩阵尚未开始。
- `outputs/20261212T1940_same_step_measurement_r1_retry4/`：行为检查执行完成，但 smoke 审计序列化遇到 callable 字段，正式参考矩阵未开始。

## 复现

```bash
MPLCONFIGDIR=/tmp/neurosync_same_step_mpl \
PYTHONPYCACHEPREFIX=/tmp/neurosync_same_step_pyc \
part2_stepcount/s2_env/.venv/bin/python \
part2_stepcount/s3a_same_step_measurement/scripts/run_round1_same_step.py \
--run-id 20261212T2000_same_step_measurement_r1_retry5
```

成功结果：`outputs/20261212T2000_same_step_measurement_r1_retry5/`。独立逐行和哈希复核记录在 `final_audit.json`，检查均通过。该结果仅讨论冻结 B、模拟 S3A 环境和假定的独立高斯额外读数；不表示真实测量收益或真实活动改善。第二轮未运行，等待审阅后确认阈值与评估预算。
