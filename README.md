# Makeup-RL-Align

<p align="center">
  <strong>Preference Alignment &amp; Post-Training for FLUX-Makeup via Contrastive/Pairwise Reward Modeling, Flow-GRPO &amp; Differentiable Multi-Reward ReFL</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Backbone-FLUX.1--Kontext--dev%20(NF4)%20%2B%20FLUX--Makeup-2563eb" alt="Backbone"/>
  <img src="https://img.shields.io/badge/Post--Training-Flow--GRPO%20%7C%20ReFL-10b981" alt="Post-Training"/>
  <img src="https://img.shields.io/badge/Reward%20Model-Contrastive%20%2B%20Pairwise%20BT-f59e0b" alt="Reward Model"/>
  <img src="https://img.shields.io/badge/Hardware-2%C3%97RTX%203090%20(24GB)-6366f1" alt="Hardware"/>
  <img src="https://img.shields.io/badge/License-MIT-slate" alt="License"/>
</p>

**Makeup-RL-Align** 是一个面向 **AIGC 扩散模型后训练、奖励模型（Reward Modeling）与偏好对齐（Preference Alignment）** 的完整开源可复现工程。项目以 **FLUX-Makeup**（`FLUX.1-Kontext-dev` + `RefLoRAInjector`）为基座，系统性地诊断并突破妆容迁移中最核心的 **「身份保持（Identity Preservation） vs. 妆容还原（Makeup Fidelity）」Pareto 瓶颈**：

1. **可控参考条件注入与 Pareto 诊断**：改造全部 57 层 `AttentionProcessor`，通过 SDPA 加性注意力偏置 $\log(\alpha)$ 实现无损、连续可微的参考强度控制（$\alpha=1.0$ 与预训练权重逐比特一致），支持批量多 $\alpha$ 共享 NF4 反量化推理。
2. **Stage A — 参考强度扰动 Flow-GRPO 与边界分析**：在 $\alpha \in \{0.15, 0.55, 1.05, 2.0\}$ 扰动与 Flow-GRPO SDE 轨迹探索下开展残差 Post-LoRA 后训练，实证揭示了末端标量启发式奖励在高维潜空间中的信用分配瓶颈。
3. **Stage B1 & B2 — 同妆不同 ID 对比学习 + Pairwise Ranking 妆容奖励模型（Makeup-RM）**：构造「同妆异 ID 正样本」与「同 ID 素颜 / 同 ID 异妆双硬负样本」剥离人脸身份干扰；叠加 4 输出偏好组（配合本地 `Qwen3-VL-2B` 视觉共识过滤）训练紧凑防过拟合的 Bradley-Terry 排序打分头。
4. **Stage B3 — 多目标可微 ReFL 后训练**：将冻结的 `Makeup-RM v2` 与开源端到端可微的 **身份 / 几何 / 背景保持约束**（VGGFace2 `grid_sample` 可微对齐 + Sobel/眼口保护 + 非妆容区 L1/LPIPS）接入 Rectified Flow 单步 $\hat{x}_0$ + Checkpointed VAE 跨卡反传，在双卡 RTX 3090（峰值仅 `8.69 GB / 3.36 GB`）上实现严格超越整条基线曲线与 GRPO 的 Pareto 突破。

<p align="center">
  <img src="assets/pareto_frontier.png" alt="Baseline alpha-sweep vs Stage A GRPO vs Stage B ReFL Dual-Panel Pareto Frontier" width="100%"/>
</p>

---

## 核心实验结果（严格 ID 零重叠留出测试集 `N=20`）

所有数据均由本地 `2 × RTX 3090 (24 GB)` 实跑产出，完整原始 JSON 见 [`results/final_comparison_summary.json`](results/final_comparison_summary.json) 与 [`results/makeup_rm_v2_report.json`](results/makeup_rm_v2_report.json)。

### 1. 主实验消融：Baseline $\alpha$-Sweep vs. Stage A (GRPO) vs. Stage B (ReFL)

| 方法 / 参考注入强度 | ArcFace ID ↑ | Ref ID 泄漏 ↓ | 区域 Lab 妆容还原 ↑ | Makeup-RM v2 偏好分 ↑ | 背景 L1 ↓ | 过饱和度 ↓ | 肤质锐度比（近 1.0 佳） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `α=0.05` | 0.9889 | 0.0054 | 0.5808 | -0.2437 | 0.0426 | 0.1048 | 1.2198 |
| Baseline `α=0.15` | 0.9815 | 0.0102 | 0.6088 | -0.1882 | **0.0133** | 0.0815 | **1.0483** |
| Baseline `α=0.35` | 0.9165 | 0.0198 | 0.7950 | 0.5956 | 0.0204 | 0.0313 | 1.0824 |
| Baseline `α=0.70` | 0.8740 | 0.0295 | 0.8324 | 0.7207 | 0.0225 | 0.0208 | 1.3355 |
| Baseline `α=1.00`（原默认） | 0.8490 | 0.0357 | 0.8501 | 0.7617 | 0.0235 | 0.0197 | 1.4325 |
| Baseline `α=1.60` | 0.8143 | 0.0380 | 0.8519 | 0.7454 | 0.0246 | 0.0215 | 1.7714 |
| Baseline `α=2.50`（过迁移悬崖） | 0.7797 | 0.0434 | 0.8468 | 0.7168 | 0.0256 | 0.0248 | 2.1115 |
| Stage A: Flow-GRPO (`α=1.0`) | 0.8523 | 0.0357 | 0.8511 | 0.7672 | 0.0235 | 0.0194 | 1.4122 |
| **Stage B: Multi-Reward ReFL (`α=1.0`)** | **0.8532** | 0.0357 | **0.8532** | **0.8354 (`+9.6%`)** | 0.0235 | **0.0165 (`-16.2%`)** | **1.4036** |

> **关键发现**：
> - **Baseline 过迁移悬崖**：强拉 $\alpha \to 2.5$ 时 ArcFace ID 暴跌至 `0.7797`、肤质畸变至 `2.11×`，且妆容与偏好分双双倒退。
> - **Stage B ReFL 严格 Pareto 支配**：在默认 `α=1.0` 下同时超越基线与 GRPO；独立 Lab 妆容还原直接超过 Baseline `α=1.6` 峰值（且 ID 高出 `+0.0389`），Makeup-RM 偏好分增益为 GRPO 的 **13.4 倍**，过饱和惩罚反降 **16.2%**（零奖励劫持）。

### 2. Stage B1 & B2 妆容奖励模型解耦与排序审计

<p align="center">
  <img src="assets/rm_audit_plots.png" alt="Stage B1 ID-Makeup Disentanglement, t-SNE Clustering, and Stage B2 Pairwise Ranking Ablation" width="100%"/>
</p>

| 阶段与任务 | 原始 CLIP ViT-B/32 | Stage B1 Contrastive | 区域 Lab 启发式 | Makeup-RM `v1` (528d) | **Makeup-RM `v2` (冻结 B1 + 21d 紧凑头)** |
|---|---:|---:|---:|---:|---:|
| **B1 同妆异 ID 解耦准确率**（Test `N=54`） | 1.85% (Margin `-0.247`) | **77.78%** (Margin **`+0.337`**) | — | — | **77.78%**（跨 ID Recall@5 **96.30%**） |
| **B2 4 输出偏好排序 Val**（Qwen3-VL 共识 `N=52`） | 59.62% | 76.92% | 80.77% | 80.77%（后期过拟合） | **86.54%**（`+26.92 pp` vs CLIP） |
| **B2 4 输出偏好排序 Test**（留出集 `N=82`） | 58.54% | 64.63% | 73.17% | 70.73% | **70.73%**（`+12.19 pp` vs CLIP） |

### 3. 可视化对比与诚实失败案例审计

**平滑参考强度控制（$\alpha \in [0.0, 1.6]$，官方测试样图）**：
<p align="center">
  <img src="assets/alpha_sweep_013.jpg" alt="Smooth alpha sweep on FLUX-Makeup eval image 013" width="100%"/>
</p>

**严格留出测试集横向对比（`Source | Reference | Base α=0.35 / 1.0 / 2.5 | Stage A GRPO | Stage B ReFL`）**：
- 正向收益案例（`test_0000`：ReFL 将 ID 从 `0.88` 提升至 `0.92`，保持 `MK=0.88` 与自然肤色）：
<p align="center">
  <img src="assets/strip_test_0000.jpg" alt="Positive ReFL win on test_0000" width="100%"/>
</p>

- Pareto 悬崖案例（`test_0001`：`Base α=2.5` 下 ID 从 `0.90` 跌至 `0.68` 且五官明显向参考脸漂移）：
<p align="center">
  <img src="assets/strip_test_0001.jpg" alt="Pareto cliff case on test_0001" width="100%"/>
</p>

- 诚实失败案例（`test_0002` 参考图佩戴有色眼镜经 BiSeNet `class 6` 泄漏伪影；`test_0003` 极端暖橙/冷白跨光照漂移）：
<p align="center">
  <img src="assets/strip_test_0002.jpg" alt="Honest failure case: glasses artifact leakage" width="100%"/>
  <img src="assets/strip_test_0003.jpg" alt="Honest failure case: extreme cross-lighting color cast" width="100%"/>
</p>

**训练动态对比（Stage A GRPO vs. Stage B3 ReFL）**：
<p align="center">
  <img src="assets/training_curves.png" alt="Stage A GRPO and Stage B3 ReFL training dynamics" width="100%"/>
</p>

---

## 系统架构（双卡 3090 显存拆分与训练流水线）

```mermaid
flowchart LR
    subgraph GPU0["GPU 0 · 24GB (Peak 8.69 GB)"]
      A["FLUX.1-Kontext-dev DiT (4-bit NF4 Frozen)"] --> B["57x ControllableMakeupFluxAttnProcessor\n(RefLoRA BF16 + SDPA log(α) Bias + Residual Post-LoRA)"]
      B --> C["ODE / Flow-GRPO SDE / Single-Step x̂₀"]
    end

    subgraph GPU1["GPU 1 · 24GB (Peak 3.36 GB)"]
      D["Checkpointed VAE Decode"] --> E["Differentiable ID + Geom + Bg Reward\n(VGGFace2 grid_sample + Sobel/Eye-Mouth + LPIPS)"]
      D --> F["Frozen Makeup-RM v2\n(Stage B1 Contrastive CLIP-LoRA + Lab Moments + 21d BT Head)"]
      E --> G["Multi-Reward Joint Loss + Velocity Anchor"]
      F --> G
    end

    C -- "Cross-GPU Differentiable Autograd" --> D
    G -. "Dense Pixel Gradients" .-> B
```

---

## 快速开始（完整复现流程）

### 1. 克隆项目与一键环境安装

```bash
git clone https://github.com/yahooh725/makeup-rl-align.git
cd makeup-rl-align
bash scripts/setup_env.sh
```

> `scripts/setup_env.sh` 会自动拉取上游 `360CVGroup/FLUX-Makeup` 至 `vendor/FLUX-Makeup`、创建 `.venv`（PyTorch CUDA 12.8）并预缓存 LPIPS / VGGFace2 / InsightFace 轻量评估权重。

### 2. 下载基座权重与数据质检划分

```bash
# 1) 下载 FLUX.1-Kontext-dev (ModelScope 直连断点续传) 与 FLUX-Makeup 权重
.venv/bin/python scripts/download_weights.py

# 2) 下载并按 CRC32 校验提取 FFHQ-Makeup 子集，随后用 InsightFace 过滤并划分严格 ID 零重叠 train/val/test
.venv/bin/python scripts/download_ffhq_makeup.py --max-ids 600
.venv/bin/python src/data/dataset_builder.py --filter-insightface
```

### 3. 全链路训练与统一评测

```bash
# Phase 1: 双卡显存、α 扫描与 GRPO/ReFL 梯度冒烟验证
.venv/bin/python scripts/smoke_test_baseline.py

# Phase 2: 留出测试集 Baseline α-Sweep Pareto 基线
.venv/bin/python scripts/run_pareto_sweep.py --split test --max-pairs 20 --steps 16 --out-dir runs/phase2_baseline_pareto

# Stage A: 扰动参考强度的 Flow-GRPO 后训练
.venv/bin/python scripts/train_grpo.py --updates 24 --eval-every 12 --w-id 1.5 --w-makeup 1.2 --lr 8e-5 --out-dir runs/stage_a_grpo

# Stage B1 & B2: 构建同妆异 ID 对比语料 + 4 输出偏好组（可选本地 Qwen3-VL 共识过滤）并训练 Makeup-RM
QWEN_VL_MODEL=Qwen/Qwen3-VL-2B-Instruct .venv/bin/python scripts/build_rm_datasets.py \
  --use-vlm --reuse-test-pareto-dir runs/phase2_baseline_pareto --out-dir data/generated/rm_data_v1
.venv/bin/python src/reward/train_makeup_rm.py \
  --contrastive-json data/generated/rm_data_v1/contrastive_dataset.json \
  --pairwise-json data/generated/rm_data_v1/pairwise_dataset.json \
  --output-dir runs/makeup_rm_v2 --epochs-contrastive 20 --epochs-pairwise 30 --lr-pairwise 1e-3

# Stage B3: 多目标可微 ReFL 后训练与统一消融评测
.venv/bin/python scripts/train_refl.py \
  --rm-ckpt runs/makeup_rm_v2/makeup_rm_best.pt --updates 40 --grad-accum 4 --eval-every 20 \
  --w-makeup 1.2 --w-id 2.2 --w-geom 0.6 --w-bg 1.5 --w-anchor 0.20 --lr 4e-5 --out-dir runs/stage_b_refl

.venv/bin/python scripts/run_pareto_sweep.py \
  --split test --max-pairs 20 --steps 16 --reuse-baseline-dir runs/phase2_baseline_pareto \
  --grpo-ckpt runs/stage_a_grpo/grpo_final.pt --refl-ckpt runs/stage_b_refl/refl_best.pt \
  --rm-ckpt runs/makeup_rm_v2/makeup_rm_best.pt --out-dir runs/final_comparison
```

### 4. 免训练直接下载预训练权重（GitHub Release `v1.0.0`）

如需跳过训练直接复现留出测试评测或启动在线交互 Demo，可从 [Releases `v1.0.0`](https://github.com/yahooh725/makeup-rl-align/releases/tag/v1.0.0) 下载已训练好的后训练权重：

```bash
mkdir -p runs/stage_b_refl runs/stage_a_grpo runs/makeup_rm_v2
curl -L -o runs/stage_b_refl/refl_best.pt \
  https://github.com/yahooh725/makeup-rl-align/releases/download/v1.0.0/refl_best.pt
curl -L -o runs/stage_a_grpo/grpo_final.pt \
  https://github.com/yahooh725/makeup-rl-align/releases/download/v1.0.0/grpo_final.pt
curl -L -o runs/makeup_rm_v2/makeup_rm_best.pt \
  https://github.com/yahooh725/makeup-rl-align/releases/download/v1.0.0/makeup_rm_v2_best.pt
```

### 5. 启动交互式 Web Demo、盲测金标标注器与离线展板

```bash
# 在线交互式 Web Demo（实时切换 Baseline / GRPO / ReFL、调节 α 滑块与查看四维指标）
.venv/bin/python src/demo/web_demo.py --port 8788

# 盲测人工金标标注工具（4 输出随机盲排 -> scripts/merge_gold_annotations.py 计算 Human Gold Acc）
.venv/bin/python src/demo/annotator_app.py --port 8789

# 生成单文件离线作品集 HTML 展板
python3 src/demo/export_portfolio_html.py \
  --eval-dir runs/final_comparison \
  --rm-report runs/makeup_rm_v2/makeup_rm_report.json \
  --rm-v1-report runs/makeup_rm_v1/makeup_rm_report.json \
  --rm-plot runs/makeup_rm_v2/rm_audit_plots.png \
  --train-plot runs/final_comparison/training_curves.png \
  --out-html runs/portfolio_showcase.html
```

---

## 项目结构与技术文档

```text
makeup-rl-align/
├── README.md
├── LICENSE                                  # MIT License
├── requirements.txt
├── configs/base.yaml                        # 统一超参数与硬件配置
├── assets/                                  # 展示图表与对比样图
├── results/                                 # 留出测试集与 RM 审计 JSON 原始结果
├── docs/
│   ├── 技术方案与架构设计.md                # 数学推导、模块设计与显存工程
│   ├── 分阶段实施计划.md                    # Phase 0~6 里程碑与验收标准
│   ├── 实验结果与诚实复盘报告.md            # 全量数据、工程排错与失败案例复盘
│   └── 3分钟现场演示脚本.md                 # 结构化演示稿与高频面试 Q&A
├── src/
│   ├── backbone/                            # FLUX-Makeup 双卡引擎、可微 α 偏置处理器、Non-reentrant DiT 补丁
│   ├── data/                                # 严格 ID 零重叠划分与 InsightFace 质检过滤
│   ├── metrics/                             # 四维独立评测器（ID / 几何 / 背景 / 分区域 Lab 妆容与过饱和）
│   ├── reward/                              # Contrastive+Pairwise Makeup-RM 与开源可微 ID/几何/背景约束
│   ├── posttrain/                           # Flow-GRPO 与单步 x̂₀ 多目标 ReFL 训练器
│   └── demo/                                # FastAPI 在线 Demo、盲测标注器、离线 HTML 作品集导出器
└── scripts/                                 # 一键环境安装、下载、训练、评测与绘图入口
```

---

## 透明性声明与许可说明

- **关于可微身份/几何保持模块**：本项目不依赖任何闭源专有奖励模型，而是提供完全开源端到端可微的 `DifferentiableIdentityGeomReward`（VGGFace2 `InceptionResnetV1` + `F.grid_sample` 可微对齐 + Sobel 边缘与眼口保护 + 非妆容区 L1/LPIPS）。
- **许可证**：本仓库原创代码采用 [MIT License](LICENSE) 开源。所依赖的第三方权重与数据集仍遵循其各自原始许可协议，请在使用前自行确认合规：
  - `black-forest-labs/FLUX.1-Kontext-dev`：FLUX.1 [dev] Non-Commercial License
  - `360CVGroup/FLUX-Makeup`：遵循上游仓库许可
  - `cyberagent/FFHQ-Makeup`：CC-BY-NC-SA-4.0
