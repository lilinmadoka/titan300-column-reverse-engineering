# Titan 单人参赛手册与独立验证

[英文视频](../outputs/validation/Titan.mp4) · [字幕](../outputs/validation/Titan.srt) · [可编辑讲稿](../tools/titan_video/narration.txt) · [英文摘要](12_titan_abstract.md) · [交互图表](../outputs/validation/index.html) · [得分 CSV](../outputs/validation/scores.csv) · [统计明细](../outputs/validation/summary.json)

本轮试验在 2026 年 12 月 12 日冻结了测量计划和求解器。结果属于赛前练习，比赛期间新增的代码、数据和贡献应单独记录。本页更新了[早期 16 帧实验](10_titan_design.md)的参赛建议。

## 现场选择

| 任务 | 建议 | 理由 |
|---|---|---|
| L1 以得分为先 | 默认 59 帧 | 新样本均分 0.9825，在全部 10 组中超过前 16 帧 |
| L1 限制在 51 帧 | 优先考虑 `--compact` | 回放均分 0.9820，少 8 帧。普通前 51 帧均分 0.9801，最低分略高 |
| L1 低预算展示 | `--frames 16` | 先按名义模型设计测量。新样本平均 0.9688，仍有失败案例 |
| L2 研究主线 | `--isolate`，75 帧 | 从区间失准定位系统偏差，再改变实验。5 组独立复测全胜 |
| L3 拓展 | 96 帧双向调节和束流测量 | 原始练习记录中，分别去掉两类观测后再拟合，3 个实例均降分 |

[赛事主页](https://kaliningroup.github.io/mic_hackathon_3/)列出的 Miro 开放日为 12 月 14 日。[L1](https://raw.githubusercontent.com/christophys/MLM3_Challenges/main/titan_column_L1/README.md)、[L2](https://raw.githubusercontent.com/christophys/MLM3_Challenges/main/titan_column_L2/README.md)、[L3](https://raw.githubusercontent.com/christophys/MLM3_Challenges/main/titan_column_L3/README.md) 目前均要求按级别、种子分别提供 JSON。准确度权重 60%，区间评分权重 40%，同分才比较采集次数。可辨识性分类另由评委对照参考分析评判。每个种子 3,000 帧是计划上限。以赛时公布的正式题面、预算、允许的观测字段、客户端和提交渠道为准。L3 依赖公开的 beam_current_A 字段。

## 独立实验

[实验协议及代码指纹](../outputs/validation/protocol.json)记录了测量顺序、样本与预算。每次拟合从相同先验出发，不将后续帧或练习标签用于选点。采集器只调用公开控制接口，练习评分与无标签求解分开。采集和拟合分批运行，未重复串行执行整个组合命令。

**L1** 使用 10 个新种子。每个种子按固定顺序采集 59 帧，另启动一次同种子实例，独立随机采 16 帧。下表每列只拟合前 N 帧，归档 JSON 仍记录实际采集 59 帧。原有 Compact 51 的回放另从相同记录按设置选出 51 帧。

| 使用帧数 | 16 | 20 | 24 | 28 | 40 | 51 | 59 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 平均分 | 0.9688 | 0.9687 | 0.9691 | 0.9689 | 0.9758 | 0.9801 | 0.9825 |
| 最低分 | 0.9373 | 0.9340 | 0.9373 | 0.9299 | 0.9525 | 0.9728 | 0.9700 |

16 帧相对独立随机采图 6 胜 4 负，平均差 +0.0089，配对重抽样 95% 区间 [−0.0072, +0.0281]。早期的 9/9 未在新样本中复现。每个种子再从原记录抽取 5 个随机子集，按列先平均，随机均分 0.9299，设计组对这些均值 9 胜。追加分析重用图像，只能作为补充证据。所有区间以仪器实例为单位、固定随机种子 20261212 重抽样 10,000 次，小样本时只作描述。

**L2** 在 117、293、469、645、821 各自独立采图两次。改变 19 个设置，其中 3 个还降低了电子枪偏转幅度。均分由 0.8126 增至 0.8488，平均提升 0.0362，五对的最小提升 0.0234。按所报标准差计算，小聚光镜半宽和增益的平均绝对误差由 7.93 和 10.08 降至 0.64 和 0.65。全部参数 ±2σ 覆盖由 130/165 增至 151/165。两种干预同时改变，无法拆分各自贡献。参数之间存在关联。

**L3** 对已有 131、257、389 逐组重新拟合。仅质心使用 79 帧，均分 0.7398。仅下降路径使用 86 帧，均分 0.7103。完整方案 96 帧均分 0.7878。删减后观测数也变化，不能将全部差异归因于观测类型。上一轮没有用这些种子调节本轮删减策略，但它们已用于之前的完整方案评估。

## 操作顺序

1. 先核对正式题目、赛前成果披露方式和赛方接口。检查上游版本，勿在当前验证环境直接覆盖固定依赖。
2. 用本机练习服务走通流程。以下命令不连接外部仪器，默认使用 Solo 作为队名。重复演练请用新的 `--out` 路径。
3. 如果赛方提供兼容的本机 HTTP 服务，再按相应级别运行 blind。服务提供种子和状态。每次须为尚未采集的新实例，预算不足或级别不匹配会在采图前退出。
4. 核对 ready 文件名、级别、种子、队名和诊断 receipt.json。只取该轮 ready 下的 JSON。不要提交 diagnostics、练习记录或本仓库中任何演练样本。工具没有上传功能。

```sh
./solo setup
./solo evidence
./solo rehearse --level L1
./solo rehearse --level L2
./solo rehearse --level L3
```

下面三条对应三种不同级别，每次只选与当前服务一致的一条。正式队名如与 Solo 不同须替换。

```sh
./solo blind --level L1 --team Solo --port 8790
./solo blind --level L2 --team Solo --port 8790 --isolate
./solo blind --level L3 --team Solo --port 8790
```

默认输出在 `runs/blind/ready/`。L1 还可选择 `--frames 16` 或 `--compact`。程序检查所有参数、数值、正标准差、分类、采集计数和拟合收敛状态。L1 前缀和 Compact 51 属于不同指令序列。遇到采集中断或数值异常时，保留诊断记录，核对赛方重试规定和剩余预算。尚未验证正式服务器、实际硬件和赛方上传渠道。

[本机演练](../outputs/validation/rehearsal/)通过上游 HTTP 服务和 ColumnClient 完成，服务端限制为公开方法。L1 50、L2 131、L3 3 分别消耗 16、75、96 次采集。没有调用 truth，三份结果与原本地练习归档逐字节一致。另从 CLI 按默认 59 帧实测 L1 364，采集记录和 JSON 内容与新归档相同，字段顺序不同。

## 从归档复现

```sh
./solo validate --refit --out runs/check
./solo ablation --out runs/check
./solo evidence --source runs/check --out runs/report
```

第一步去掉 `--refit` 将从头采集两个级别的 1,500 帧，耗时较长。最后一条仅需标准库。直接重建归档网页用 `./solo evidence`。视频是带英文合成旁白的赛前预演。在 macOS 上安装 Google Chrome、Samantha 语音和 Python 依赖 playwright 1.66.0、imageio-ffmpeg 0.8.2 后可用 `tools/titan_video/build.py` 重建。若实验数字有变，先同步修改讲稿和片中文字。

## 答辩准备

**Why use 59 frames if 16 are informative?** All ten new columns scored higher at 59. The short plan is useful under a hard time limit. The published scoring rule puts accuracy and interval quality first.

**Did you tune the correction on the test columns?** I developed the change on an earlier cohort, then froze the solver and compared both plans on five additional L2 columns. All five improved.

**Can the improvement be attributed to one lens setting?** Two controls changed together. A factorial experiment at fixed budget would separate their contributions.

**Can this run on a real microscope?** I verified the public simulator interface. Hardware testing still needs an instrument-specific protocol and independent calibration.
