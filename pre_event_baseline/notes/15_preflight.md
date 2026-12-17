# Titan 2.4 单人赛前检查

北京时间 2026-12-15。只使用已有模拟器、旧练习结果和公开接口。以下是赛前准备，不计作正式评测。保留 [12 月 13 日清单](13_pre_event.sha256) 与[本次增量清单](15_preflight.sha256)，复用时分开披露赛前工作、赛时工作和 AI 辅助。

## 最可能影响结论的地方

![L2 和 L3 的参数增分分解](../outputs/pre_event/contributions.png)

[逐参数表](../outputs/pre_event/parameters.csv)按每台镜筒先计算参数得分 0.6 × 准确度 + 0.4 × 区间分。每个参数的平均分差除以本级参数数目即为其对总分的贡献。所有贡献相加等于[逐镜筒配对差](../outputs/pre_event/pairs.csv)的均值。占比用净增分作分母，可受负项抵消影响。分组在查看结果后提出，仅作探索。

- **L2** 的 5 台镜筒中，小聚光镜增益和半宽两项每次都改善，合计贡献 +0.01911，占总增分 +0.03619 的 52.8%。改进后 C3 位置参数分数仅 0.2105，469 号两种设置都在参数边界。C3 增益和半宽各有 4/5 台没有提高。不能把整体获益推及每个元件。
- **L3** 的 3 台镜筒中，C1、C2 透镜八个参数贡献 +0.04158，占净增分 +0.04796 的 86.7%。这里排除了 C2 光阑。三台的测量雅可比矩阵数值秩都从 44 增至 52。仅质心组的 C1、C2 八个局部标准差与先验之比均为 1。数值满秩也不保证精确可辨识。C2 光阑位置和 C3 位置在三台上均未改善。
- **关键混杂因素**是旧 L3 设计只在 17 个束流帧里改变 C1、C2。拿掉这 17 帧同时取消了两片透镜的扫描。已有结果比较两套测量，无法把收益完全归给束流。参见[原始设计](../src/titan_extended.py#L23-L81)和[文献笔记](14_paper_review.md)。
- **L1** 的 10 台镜筒中，59 帧相对 Compact 51 回放胜 7 台，平均仅多 0.00052。均用同一 59 帧记录，按得分优先仍选 59 帧。与普通前 51 帧的比较另见[原验证](11_titan_validation.md)。

## 开赛后按顺序执行

1. 查 [官方日程](https://kaliningroup.github.io/mic_hackathon_3/agenda/)、[Slack](https://app.slack.com/client/T07U7HVS53J/C07U7HVTW7J) 及 [Miro](https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989) 的最新规则，特别是赛前复用、AI 披露、允许观测和预算。新代码和输出另存，保留差异。下列数字用于本地练习，不用于确定官方实例或预算。
2. 按[预先选定的练习分组](../outputs/pre_event/protocol.json)，开发 4 台，L2 留出 8 台，L3 留出 6 台。将本地 outputs、runs、.scratch 中可识别的历史记录种子排除后按哈希排序。只保证未与清单中 51 个编号重叠。冻结方案、评测指标和代码指纹之后再接触留出组，不能根据留出分数反复选模型。新练习只用公开模拟观测，使用允许的评分器，不调用隐藏真值接口。
3. L2 优先跑同一批镜筒的四组各 75 帧。A 为原始，B 只调整 19 帧 C1、C2，C 只降低 3 帧偏转驱动，D 两项都做。保持其余命令和求解器固定。主比较 D−A，另外报告 B−A、C−A 和 D−B−C+A。后者只解释为该评分尺度上的交互。学习模块另与相同观测下的纯物理基线比较，按镜筒拆分，训练数据独立于留出组。
4. L3 固定 96 帧。先比较共同的 79 帧加 17 帧束流，与 79 帧加 17 帧可测质心的扫描。两组都应改变 C1、C2，尽量匹配调节路径，记录为获得可测质心必须额外改变的设置。再对同一组采集记录屏蔽束流项，检验读数的增量价值。若图像无法获得有效质心，保留失败和实采计数。不能用少了 17 帧的方案替代同预算对照。
5. 报告每台镜筒的配对差、均值、最差值、胜负、覆盖率、区间分、参数触界和拟合失败。采集数或模式错误、数据泄漏、未收敛时停止生成可交付结果并保留诊断。触界本身需复查。候选方案只有在相同预算下有可复现收益时才替换基线。没有收益也保留结果。

## 本地复核

[演练收据](../outputs/pre_event/rehearsal.json)记录四次本机回环 HTTP 实测。L1 16 帧和默认 59 帧、L2 75 帧、L3 96 帧合计 246 帧。每次收据哈希、参数清单、采集计数及收敛状态核对通过。测量记录和预测 JSON 经解析后与归档一致，四次没有触界。服务只允许规定的公开方法。这些样例不能提交，未验证赛方正式服务器。

从项目根目录运行，先用原有环境及已有演练结果复核。

```sh
python3 tools/pre_event/score_audit.py
.scratch/solo-venv/bin/python tools/pre_event/chart.py
.scratch/solo-venv/bin/python tools/pre_event/check_blind.py runs/preflight-20261215/rehearsal
.venv/bin/python -m pytest -q tests tools/pre_event
shasum -a 256 -c notes/15_preflight.sha256
```

如需在新目录完整重演，以下命令顺序执行。图表使用中文字体。旧脚本和命令行参数保持不变。

```sh
set -e
run_dir=$(mktemp -d "$PWD/runs/rehearsal.XXXXXX")
for level in L1 L2 L3; do
    ./solo rehearse --level "$level" --out "$run_dir"
done
NUMBA_NUM_THREADS=6 .scratch/solo-venv/bin/python tools/pre_event/check_blind.py "$run_dir" --run-default-l1
.scratch/solo-venv/bin/python tools/pre_event/check_blind.py "$run_dir"
```
