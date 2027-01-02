# Flora 与 FF 复现指南

本分支使用预提取的骨架特征。运行环境沿用 Flora 的 Linux、CUDA、PyTorch、NumPy、PyYAML、pandas 和 Transformers 环境。脚本需要支持 `torch.load(..., weights_only=True)` 的 PyTorch。请在仓库根目录执行。数据与模型请按[原作者说明](https://github.com/cseeyangchen/Flora/tree/5ce56fdafd58a5cdd144554b2b381c19855e52d7)准备。

## NTU Xsub 表 1 的 ZSL 与 GZSL

`run_ff_table.py` 对应[原论文表 1](https://openaccess.thecvf.com/content/CVPR2026F/papers/Chen_Learning_by_Neighbor-Aware_Semantics_Deciding_by_Open-Form_Flows_Towards_Robust_CVPRF_2026_paper.pdf#page=6)带 † 的 SynSE 特征。仅需本地 CLIP 和四个 SynSE 特征文件。脚本还会到相邻的 `../flora1/` 目录查找资源。先在仓库根目录运行以下命令。

```bash
python run_ff_table.py --check
python run_ff_table.py --splits 55_5 --seeds 1
cat output/ff_table/table1/table1.md
```

全量运行会复用同名实验中已经完成的任务。脚本核对提交号和参数，不检查每个数据文件的内容。更换代码、数据或需要全新实验时请更换 `--run` 名字。避免同时写入同一实验目录。中断后可重复原命令，未完成的单次训练会从头开始。

```bash
python -u run_ff_table.py
cat output/ff_table/table1/table1.md
```

四个划分依次是 NTU60 的 55/5、48/12 和 NTU120 的 110/10、96/24。种子为 1、2、3。每个划分和种子分别执行 ZSL 和 GZSL 训练，使用 YAML 中对应的邻居融合权重，共 24 次。保留中间评估的 VAE 随机采样，只在固定第 1200 步计算测试成绩。每个设置内部的三种推理共享模型权重。

- Flora 为本仓库预提取特征实现的采样对照，时间步 0.5。Early 共享采样，时间步 0.1。FF 使用后验均值和时间步 0。三行均为本地实验，独立原版复现见下节。
- Acc 只在未见类上分类。GZSL 在全部类别上分类，按原代码比较已见类与未见类的最小完整 MSE 之比。比值大于配置的 0.75 时选择未见类，否则选择已见类。FF 在取比值前加回查询平方范数项。首个批次用相同随机数核对 Flora GZSL 预测，并抽查 FF 与直接计算的误差。未使用测试标签调阈值。
- S 和 U 分别按已见、未见样本统计准确率。每个种子先计算 H = 2SU/(S+U)，再跨种子平均。零分母时 H 记为 0。
- `output/ff_table/table1/` 中，`table1.csv` 是按论文顺序排列的宽表，`table1.md` 便于终端阅读，`summary.csv` 包含标准差，`seeds.csv` 保存逐种子成绩。汇总只覆盖本次命令选中的已完成配对。若运行过子集，重新执行全量命令即可恢复全表。每次训练还保存日志、预测、推理权重和配置记录。

## 先跑 NTU60 SynSE 48/12

```bash
python reproduce.py check
python reproduce.py ff --run mentor1
python reproduce.py official --run mentor1
cat output/reproduce/mentor1/{ff,official}/report.md
```

默认使用种子 1、2、3，第 1200 步评估。想先验证一个种子，可以另用 `python reproduce.py ff --seeds 1 --run smoke1`。每条训练命令都从头训练。目录已存在时默认停止。重新做独立实验请换一个 `--run` 名字。中断后给原命令追加 `--resume` 可跳过已完成结果，未完成的训练可能从头开始。恢复时应保持代码、文件内容和环境不变，脚本只核对提交、路径和运行参数。

## 三条路径的区别

| 命令 | 训练与评估 | 汇报时的标注 |
| --- | --- | --- |
| `ff` | 本分支的默认训练配置，每个种子训练一次，三个推理方法共用该次模型 | 同一权重的配对对照 |
| `official` | 用 Git 从本地历史导出[作者提交 5ce56fd](https://github.com/cseeyangchen/Flora/commit/5ce56fdafd58a5cdd144554b2b381c19855e52d7)到临时目录，调用未经修改的 `main.py` 和对应 YAML，仅指定种子与文件路径 | 作者代码独立复现 |
| `compat` | 对该临时副本做两处修改，使用预提取特征时跳过 Shift-GCN 导入与初始化，并跳过 ZSL 不使用的 GZSL 数据加载 | 预提取特征兼容版，单独标注 |

`official` 不会自动切换到兼容版。原版额外初始化 Shift-GCN 可能改变随机数序列，因此同一个种子也可能得到不同权重。独立复现请汇报 `final_1200`，日志中的 `best_diagnostic` 是测试过程中最高值，只用于诊断。原版日志精度为两位小数。比较推理方法的净变化请用 `ff` 的配对差值。

## 数据与依赖

- `check` 只做预检查。它列出数据、CLIP 配置、原版权重、CUDA 和扩展是否可用，不会下载或训练。检查范围包含原版专用的 GZSL 数组与 Shift-GCN 依赖。
- 脚本依次尝试仓库根目录、`pretrain_skeleton/`、`../Flora/` 和 `../Flora/pretrain_skeleton/` 下的配置路径。CLIP 目录 `clip-vit-large-patch14-336/` 需要完整的 tokenizer 和模型文件。特征放在 `skeleton_features/synse_features/` 和 `skeleton_features/sadave_features/`。
- `official` 对 SynSE 还需要 YAML 列出的 `pretrain_skeleton/save_models/*.pt`。原版所有协议都会导入 `shift_cuda`。未安装时脚本尝试在临时目录编译上游扩展，要求有匹配的 CUDA Toolkit、nvcc 和 C++ 编译器。不会全局安装。原版会同时读取 `gzsl_data` 和 `gzsl_label`，即便运行 ZSL。FF 的 SynSE 也会读取这两个数组。
- 缺少原版权重或无法编译时，仍可独立运行 `ff`。如果要做兼容版对照，显式运行 `python reproduce.py compat --run mentor1`。
- 使用浅克隆且缺少上游提交时，先执行 `git fetch https://github.com/cseeyangchen/Flora.git 5ce56fdafd58a5cdd144554b2b381c19855e52d7`。

## 完整实验

```bash
python reproduce.py check --protocol all
python reproduce.py ff --protocol all --run full1
python reproduce.py latency --run full1
python reproduce.py official --protocol all --run full1
```

`--protocol` 可选 `48_12`、`55_5`、`110_10`、`96_24`、`pku1`、`pku2`、`pku3` 或 `all`。前四项使用 SynSE，后三项使用 PKU-MMD I 的 SA-DVAE 划分。完整 FF 和原版各训练 21 次。计时命令仅依赖同名完整 FF 实验的 21 份结果，不再训练。

每个实验的结果保存在 `output/reproduce/<run>/<track>/`，均不纳入版本控制。

- `manifest.json` 记录提交、种子、协议、路径。`seeds.csv` 保存逐种子结果。`report.md` 按协议列出均值与种子间样本标准差。种子仅一个时省略标准差。
- `ff/zero_flow_synse/summary.csv` 的 `zero_mu` 与 `ff/zero_pku/summary.csv` 的 `FF` 对应同一方法。完整计时后 `ff/zero_paper/by_split.csv` 汇总准确率、宏平均和配对差值。两个延迟表为 `ff/zero_latency/latency.csv` 与 `ff/zero_paper/pku_latency.csv`。
- 计时为预热后的单样本分类头延迟，输入特征已驻留设备，类别参数已构建。报告 GPU、批大小、计时边界和对照实现。分类头加速不能直接换算成完整骨架识别系统的加速。

## FF 的计算与验证

`mid` 为带 VAE 采样的 Flora 中点推理，时间步为 0.5。`early` 保留采样并把时间步改为 0.1。FF 使用两个编码器的后验均值，在时间步 0 计算速度场。记骨架向量为 $u$，类别 $c$ 的语义 token 均值编码为 $h_{cj}$，维数为 $D$。对固定模型和候选类，预计算

$$
p_{cj}=(1-\sigma_{\min}/\sigma_{\max})h_{cj}+v_\theta(h_c,0)_j,\qquad
w_c=\frac{1}{J}\sum_j p_{cj},\qquad b_c=\frac{1}{JD}\sum_j\|p_{cj}\|^2 .
$$

展开直接计算的均方误差可以得到

$$
\frac{1}{JD}\sum_j\|u-p_{cj}\|^2
=\frac{\|u\|^2}{D}+b_c-\frac{2}{D}u^\top w_c .
$$

第一项对每个类别相同。只需用后两项取最小值，分类时无需为每个样本和候选类别重复执行速度网络。偏置保留所有 token 的平方范数平均。模型或候选语义变化后要重新构建缓存。

`changes` 比较 FF 与直接计算均值版时间步 0 的 Top-1 预测，`max_error` 比较加回公共项后的最大绝对误差。二者不能用来说明 FF 与原始时间步 0.5 等价。准确率用百分数，差值用百分点。请同时报告相对 `mid` 与 `early` 的变化，保留下降的划分。

## 原有实验脚本

`run_zero_synse.py`、`run_zero_pku.py`、`run_zero_latency.py` 和 `run_zero_paper.py` 保留原有默认路径。独立运行这些脚本时可能复用 `output/` 的旧结果。新实验建议统一使用上述 `reproduce.py` 入口。`run_zero_factors.py` 用于 SynSE 分解实验。`probe_zero_flow.py`、`check_zero_holdout.py`、`run_zero_guard.py` 依赖早期代理划分缓存，无需用于正式复现。
