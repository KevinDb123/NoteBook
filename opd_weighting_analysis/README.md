# On-Policy Distillation 中随机 Token 加权现象的数学推导、红队复核与真机验证方案

> [!NOTE]
> **对位平台规格（已确认）**：**GKD 框架下的 Teacher Top-256 截断重归一化 Reverse KL** + **`[0.5, 1)` 权重经 `w.sum()` 自归一化** + **小 batch size**（已有实测“调大学习率效果不好”）。
> - 因为权重已做 `w.sum()` 自归一化，**`Const(0.75)` 引发的 $1.33\times$ 裁剪放宽混淆已被数学严格消除**（SymPy Proof 18C），无需再单独测 `Const(0.75)`。
> - 因为截断对象是 **Teacher Top-256 后重归一化**，新增的 **§1.5 规范盲区定理（SymPy Proof 18A/18B）** 直接切中当前 loss 的 1000 步尾部概率泄漏隐患，并给出即插即用的 **257 桶精确下界 + `JSD-to-RKL`** 代码。

> [!CAUTION]
> **核心红队审计结论（经过三轮独立核查 + Exp 13 补测对照）**：
> 1. **严格成立的数学骨架（18 项 SymPy 零残差符号证明，与模型规模无关）**：随机权重的矩与 Kish ESS、梯度三项正交分解、经验 Fisher 方差注入 $\frac{\sigma_w^2}{N}\hat{F}_k$、置换无放回方差 $\frac{\operatorname{Var}_{\text{emp}}(w)}{N-1}(\hat{F}_k-\bar{g}_k^2)$、线性化二次模型下的 OU-SDE 风险比、非线性 IFT 非可实现目标偏置与 Cosine-LR 非对称性、变长掩码 $\Lambda_L \ge 1$、一维 Bellman–Wiener 步长、按官方 Lion 约定（Chen et al., 2023）的线性动量 `71.07×` 抵消，以及 **Teacher Top-$K$ 截断重归一化的尾部规范盲区与 $(K+1)$ 桶精确 DPI 下界**（见 [symbolic_formal_proofs.py](symbolic_formal_proofs.py)；*符号零残差只保证代数推导无误，不保证建模假设在真实神经网络上成立*）。
> 2. **本地微缩 Transformer（~3.3 万参数，2,185 次运行）中被数据反驳或大幅降级的结论**：
>    - **纯随机加权 `U(0.5, 1)` 在微缩平台上没有可检出的区间平均增益**：37 组正常对照（对应 **21 个独立基线配置**，含 16 对共享 RNG 流的 `RawRand`/`NormRand` 近似重复，配对内符号一致 `15/16`）的 Early(50–500) 均值平均为 **`-0.03%`**（仅 `15/37 = 40.5%` 为正）；虽然 5 检查点峰值（Peak）为正的比例是 `89.2%`，但 9 组故意负对照（有效独立配置约 **5 个**）的 Peak 为正比例也高达 **`77.8% (7/9)`**，统计上无法区分。因此**微缩平台并未复现真机大模型上的 `+2.x%` 效应**，“非均匀强于均匀”在本地数据上不成立，必须在真机 GPU 上用多 seed 核验。
>    - **`IBV-AdamW` 与 `Wiener-IBV-AdamW` 的“坐标选择性阻尼”机理被 Exp 6 `NormIBV` 与 Exp 13 补测证伪**：
>      - 在 Exp 6 Suite A（8 seeds）中，补回中位步长的 **`NormIBV-AdamW(0.5)` 收益完全归零（Early `-0.05%, p=0.90`；Late `-0.04%, p=0.94`）**；
>      - 在 Exp 13 同 8 seeds 补测中，**单纯把标准 AdamW 学习率降到 `0.6×`（Full-RKL）或 `0.4×`（GRPO）就在当前样本量下数值高度接近 `IBV-AdamW` 与 `Wiener-IBV` 的早/后期曲线**（如 Full-RKL：`Base(0.6*lr)` Early `+1.92%` / Late `-2.96%` vs `IBV-AdamW` Early `+1.91%` / Late `-3.17%`；GRPO：`Base(0.4*lr)` Early `+3.14%` / Late `+2.20%` vs `Wiener-IBV(c=1.0)` Early `+3.28%` / Late `+1.99%`，差距 `0.14%–0.21%`，未做 TOST 等价性检验；注：Full-RKL 侧未补测 `0.4×/0.5× lr`，该数值对应仅限于 GRPO 侧）。因此其在本平台上的收益主要与**全局有效步长收缩**一致，尚无证据支持“坐标选择性 Fisher 阻尼超越调小学习率”。
>    - **`a = 0.5` 不是实证 Pareto 膝点**：Exp 7 $a$-扫描显示 $a \le 0.25$ 明显变差，但 $a = 0.50$（Early `68.39%` / s1000 `81.20%`）与 $a = 0.75$（`68.06% / 81.90%`）及不加权 $a = 1.00$（`68.36% / 81.40%`）**无统计差异**，没有内部最优。
>    - **论文加权“非语义”的微缩证据边界**：除 `Paper-TeacherP` 在非可实现 `Full-RKL` 上因偏置显著崩跌（比自身打乱版差 `-4.08% / -3.21%`）外，其余复现方法本身对 `Base(1)` 几乎无增益（`-0.36% ~ -0.02%`），全部 20 组 `Paper vs Shuffle` 臂的标称符号检验不显著（Early `-0.39%`, `11/20` 负, $p=0.824$；Late `-0.10%`, `8/20` 负, $p=0.503$）。因此**真机上论文方法是否真有语义贡献，必须回到真机上跑 `Paper vs Shuffle` 与小 `lr` / `warmup` 基线裁决**。

---

## 一、经过 SymPy 零残差验证的精确数学骨架（模型规模无关）

以下结论全部通过 SymPy 零残差符号验证（[symbolic_formal_proofs.py](symbolic_formal_proofs.py)，18/18 通过），为真机诊断提供可证伪的理论假说：

### 1.1 权重分布矩与 Kish 有效样本比例

对 $w_t \sim U(a, 1)$（$a \in [0, 1)$）：

$$\mu_w(a) = \frac{1+a}{2}, \quad \sigma_w^2(a) = \frac{(1-a)^2}{12}, \quad c_w^2(a) \triangleq \frac{\sigma_w^2}{\mu_w^2} = \frac{(1-a)^2}{3(1+a)^2}, \quad \frac{\operatorname{ESS}(a)}{N} = \frac{1}{1+c_w^2(a)} = \frac{3(1+a)^2}{4(1+a+a^2)}$$

- 从 $a = 0$ 到 $a = 0.5$：**绝对方差 $\sigma_w^2$ 缩小 $4\times$（$1/12 \to 1/48$）**，**相对方差 $c_w^2$ 缩小 $9\times$（$1/3 \to 1/27$）**，Kish 有效样本比例从 `75.00%` 升至 `96.43%`（截断映射 $\max(0.5, U)$ 精确为 $\mu_w=5/8, \sigma_w^2=5/192, c_w^2=1/15, \operatorname{ESS}/N=93.75\%$）。
- **准确区分**：向梯度注入的绝对协方差 $\frac{\sigma_w^2}{N}\hat{F}_k$ 取决于 $\sigma_w^2$（缩小 $4\times$）；进入尺度不变优化器分母的相对阻尼 $\gamma_j = (1 + c_w^2 \rho_j)^{-1/2}$ 取决于 $c_w^2$（缩小 $9\times$）。
- **`w.sum()` 自归一化恒等式（Proof 18C）**：当损失写为 $\frac{\sum_t w_t \ell_t}{\sum_t w_t}$ 时，对任意常数 $c > 0$，将 $w_t$ 缩放为 $c w_t$ 损失**恒等不变**（因此 $\mu_w = 0.75$ 不会引发未归一化裁剪放宽 $1.33\times$ 混淆，且等价于每批均值严格锁死为 `1.0` 的权重）。

### 1.2 梯度三项正交分解、Fisher 注入与置换方差

$$\tilde{g} = \frac{1}{N}\sum_{t=1}^N w_t g_t = \mu_w g + \frac{1}{N}\sum_{t=1}^N (w_t - \mu_w)\,\mathbb{E}[g_t \mid w_t] + \xi, \qquad \operatorname{Cov}_w(\xi) = \frac{\sigma_w^2}{N}\hat{F}_k \quad (\text{当 } w_t \perp g_t)$$

- **AdamW / RMSprop 稳态阻尼近似及其有界峰度前提**：$\mathbb{E}_w[\tilde{g}_{k,j}^2] = \mu_w^2\!\left(g_{k,j}^2 + \frac{c_w^2}{N}\hat{F}_{k,jj}\right)$，稳态有效步长缩放因子 $\gamma_j = \frac{1}{\sqrt{1 + c_w^2\rho_j}}$，其中 $\rho_j = \frac{1}{1+(N-1)\bar{c}_j}$。由二阶 Jensen 展开 $\mathbb{E}[v_\infty^{-1/2}] = \mu_X^{-1/2}\!\left[1 + \frac{3}{8}\frac{1-\beta_2}{1+\beta_2}\operatorname{CV}^2(g_j^2) + \dots\right]$（$\operatorname{CV}^2(g_j^2) \triangleq \operatorname{Var}(g_j^2)/(\mathbb{E}[g_j^2])^2$），在 $\beta_2=0.999$ 时需满足 **$\operatorname{CV}^2(g_j^2) \lesssim 2.13$** 才保证相对误差 $< 0.04\%$（仅 $\operatorname{CV}^2 \ll 1999$ 只保证误差 $\ll 37.5\%$）；重尾梯度下 $\operatorname{CV}^2(g_j^2)$ 可远大于 2，本研究**未实测**真实梯度平方峰度，故该近似的定量精度仍属理论假设。
- **无放回批内置换（Shuffle Null / Stratified-ZeroSum）**：对任意固定权重向量做随机置换 $\pi$，期望语义偏置严格为 $0$，精确方差为 $\operatorname{Var}_\pi(\tilde{g}) = \frac{\operatorname{Var}_{\text{emp}}(w)}{N-1}(\hat{F}_k - \bar{g}_k^2)$（自动扣除纯信号项 $\bar{g}_k^2$）。
- **未归一化裁剪放宽与 `RawRand`/`NormRand` 冗余说明**：若未做 `w.sum()` 归一化，则 $\operatorname{clip}(\mu_w g, C) \equiv \mu_w\operatorname{clip}(g, C/\mu_w)$（AdamW 中等价于裁剪阈值放宽 $1.333\times$，SGD 中未裁剪步缩水 $0.75\times$）。在我们的微缩代码中，`RawRand(U0.5,1)` 与 `NormRand(U2/3,4/3)` 共用同一随机流且满足 $w_{\text{norm}} \equiv \frac{4}{3}w_{\text{raw}}$、同 $c_w^2=1/27$，因此在 AdamW/RMSprop 下二者本质上是**同一个臂**，仅在触发裁剪的步上因阈值差 $4/3$ 分叉（下文表 2 两行须合并解读）。

### 1.3 平方二阶矩整流 vs 线性动量抵消（含官方 Lion 约定核对）

对每步注入的零均值随机权重噪声 $\xi_k$（$\operatorname{Var}(\xi_k) = \Sigma_r$）：
- **平方二阶矩累加器（`AdamW` / `RMSprop`）**：先平方再 EMA，$\mathbb{E}[v_\infty] = \mu^2 + 1.0\cdot \Sigma_r$（整流保留系数恒为 **`1.0`**）。
- **官方 `Lion`（Chen et al., NeurIPS 2023, Program 1）**：$c_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$（$\beta_1=0.9$），$m_t = \beta_2 m_{t-1} + (1-\beta_2)g_t$（$\beta_2=0.99$）。先做线性 EMA 再取 `sign`，稳态方差保留系数为：

$$\alpha_{\text{Lion}} = (1-\beta_1)^2 + \beta_1^2\frac{1-\beta_2}{1+\beta_2} = 0.01 + 0.81\cdot\frac{0.01}{1.99} = \frac{14}{995} \implies \mathbf{71.07\times\text{ 抵消}}$$

  *（注：若非标准实现互换 $\beta_1/\beta_2$，则保留系数为 $0.0517 \approx 19.4\times$ 抵消；两种约定下线性动量均强力抵消零均值噪声。）*
- **`Muon`（$\mu=0.95$ 线性动量 + Newton-Schulz 正交化）**：无平方二阶矩，普通动量将噪声相对方差压低 $\frac{1-\mu}{1+\mu} = \frac{1}{39}$（`39×`，Nesterov 约 `33×`）。

#### 优化器结构分类（明确区分“已测”与“未测事前预言”）

| 类别 | 优化器 | 理论预言（对随机加权噪声的保留机制） | 当前实证状态 |
| :--- | :--- | :--- | :--- |
| **逐坐标/矩阵平方整流** | `AdamW`、`RMSprop` | 整流系数 `1.0` | **已测**（微缩平台均值无稳健提点；需真机检验） |
| | `Adam`/`NAdam`/`RAdam`/`AMSGrad`、`AdaBelief`、`Sophia-G`（逐元素 GN 平方）、`Shampoo`/`SOAP`、`Adafactor`/`LAMB` | 整流系数 `1.0`（`AdaBelief` 分母减去主信号 $m_k$，对噪声相对更敏感；`Sophia-G` 为逐元素采样 GN 平方） | **未测事前预言** |
| **粗粒度或无动量符号** | `Adam-mini`（块级标量 $v$）、无动量 `SignSGD` ($\beta_1=0$) | `Adam-mini` 削弱块内选择性；无动量 `SignSGD` 保留 `erf` 阻尼 | **未测事前预言** |
| **线性动量 / 无平方整流** | `SGD`、`GlobalNormSGD`、标准 `Lion` | 缺乏按坐标平方整流；`Lion` 线性抵消 `71.07×` | **已测**：SGD（250× LR 扫频）、GlobalNormSGD（`+0.03%/-0.04%`）、Lion（12× LR 扫频 Early 均 $\le 0$） |
| | `Muon`、`Sophia-H`（未加权真 Hessian 对 $w_t$ 线性） | `Muon` 抵消 `33×–39×`；`Sophia-H` 不向分母注入 $\hat{F}_k$ | **未测事前预言** |

### 1.4 非可实现蒸馏退化、小 Batch 标度律与变长掩码公式

- **线性化二次模型 OU-SDE 稳态超额风险**：当最优点处 $\hat{F}(\theta^*) \succ 0$（强→弱非可实现），随机加权稳态风险比基线放大 $\sqrt{1+\delta_j}$ 倍，而净分子 `IBV` 缩小为 $1/\sqrt{1+\delta_j}$ 倍（理想二次模型下严格成立；但**在有限步数神经网络中，缩小有效步长同样会拖慢收敛速率，见第二节 Exp 13**）。
- **非线性 IFT 目标偏置**：$\mathcal{L}(\theta_w^*) - \mathcal{L}(\theta^*) = \frac{1}{2}\|\operatorname{Cov}(w_t/\mu_w, g_t(\theta^*))\|_{(H^*)^{-1}}^2 + O(\|\operatorname{Cov}\|^3)$。Cosine LR（$\eta_k \to 0$）能抹平随机加权的 $O(\eta_k)$ 方差惩罚，但消不掉论文加权的 $O(1)$ 偏置。
- **AdamW 小 Batch 标度律（Malladi et al., NeurIPS 2022）**：当你的 batch size $B_{\text{ours}}$ 显著小于原论文 $B_{\text{paper}}$ 时，等价信噪比学习率应满足 $\eta_{\text{ours}} = \eta_{\text{paper}}\sqrt{B_{\text{ours}} / B_{\text{paper}}}$。若未按 $\sqrt{B}$ 缩小学习率，小 batch 下的 `Base(1)` 天然处在偏大 `lr` 的噪声边缘（这也解释了为何实测“调大 `lr` 变差”）。
- **变长 Rollout 掩码**：`Sequence-Mean` 相对 `Token-Mean` 使随机权重注入方差膨胀 $\Lambda_L = \mathbb{E}[L]\mathbb{E}[L^{-1}] \ge 1$（短序列 token 权重按 $1/L_i^2$ 放大）；变长微批的无偏标准误估计器为 $\widehat{\operatorname{SE}}^2_{\text{varlen}}(\bar{g}) = \frac{1}{M-1}\sum_m \frac{N_m}{N_{\text{tot}}}(g^{(m)}-\bar{g})^{\odot 2}$。

### 1.5 Teacher Top-256 截断重归一化的规范盲区与 257 桶精确下界（SymPy Proof 18）

针对 **Teacher Top-256 截断后重归一化 Reverse KL**（记 $S_{256} = \operatorname{TopK}(z_T, 256)$，切片重归一化分布为 $\tilde{p}_S, \tilde{p}_T$），SymPy Proof 18A 严格证明其逐 logit 梯度满足：

$$\frac{\partial \ell_t^{\text{renorm}}}{\partial z_S(u)} \equiv 0 \quad (\forall u \notin S_{256}), \qquad \sum_{v \in S_{256}} \frac{\partial \ell_t^{\text{renorm}}}{\partial z_S(v)} = \sum_{v \in S_{256}} \tilde{p}_S(v)\!\left(\log\frac{\tilde{p}_S(v)}{\tilde{p}_T(v)} - D_{\text{KL}}(\tilde{p}_S \| \tilde{p}_T)\right) \equiv 0$$

- **尾部概率泄漏盲区（Tail-Mass Leakage）**：`renorm` 损失只约束 $S_{256}$ 内部 256 个词的相对 logit 差，对 $S_{256}$ 整体相对于其余 $V - 256 \approx 15\text{万}$ 个尾词的绝对概率质量**完全盲目**！而 On-Policy `generate()` 在完整词表上采样——一旦 500–1000 步中因 weight decay 或表示漂移导致学生概率泄漏出教师 Top-256，截断重归一化损失给出精确为 `0` 的拉回梯度。
- **257 桶精确下界修复（Exact $(K+1)$-Bucket DPI KL，SymPy Proof 18B）**：利用学生前向本就算好的全词表 `logsumexp(z_S)`，将剩余 $V - 256$ 个尾词折叠成**第 257 个精确尾桶** $p^{\text{rest}} = 1 - \sum_{v \in S_{256}} p(v)$：

$$D_{\text{KL}}^{(257)}(p_S \| p_T) = \sum_{v \in S_{256}} p_S(v)\log\frac{p_S(v)}{p_T(v)} + p_S^{\text{rest}}\log\frac{p_S^{\text{rest}}}{p_T^{\text{rest}}}$$

  精确链式法则证得 $D_{\text{KL}}^{\text{full}} - D_{\text{KL}}^{(257)} = p_S^{\text{rest}}\,D_{\text{KL}}\bigl(p_S(\cdot \mid \text{rest}) \,\|\, p_T(\cdot \mid \text{rest})\bigr) \ge 0$（全词表 KL 的严格变分下界，教师只需多存 1 个标量 $\log p_T^{\text{rest}}$）。在 [opd_optimizers_and_weights.py](opd_optimizers_and_weights.py) 单元测试中，面对学生 `99.3%` 尾部泄漏（教师真实尾质量 `11.97%`），**截断重归一化梯度为 `0.0`（完全卡死），而 `TopK257BucketGKDLoss` 精确将学生尾质量拉回至 `11.97%`**。

---

## 二、全量审计后的实证结果（统一口径、含所有零结果与 BH-FDR 校正）

> **统计口径统一说明**：全部表格严格区分 **Early（50–500 步 5 检查点均值）**、**Late（1000–1200 步 2 检查点均值）** 与 **真 `s1200`（第 1200 步单点均值）**，绝不混列。配对 $t$ 检验 $p$ 值仅反映**固定 1,000 题测试集下，种子变动（采样 rollout + 批顺序 + 权重 RNG，共享初始权重）的配对方差**，不含测试集抽样误差或跨任务变异；Exp 13 的三点学习率网格 `{0.8×, 0.6×, 0.4×}` 存在轻度网格挑选（赢家诅咒）效应。以下全部 8-seed `Exp 6 + Exp 12B + Exp 13` 臂（共 27 臂 × Early/Late = **$M = 54$ 项统一检验族**）的 BH-FDR 校正 $q$ 值均由脚本一次性精确输出。

### 2.1 最关键的发现：Exp 6 + Exp 12B + Exp 13 同 8-Seed 完整对照表（含 `NormIBV`、真 `s1200` 与 `lr` 匹配基线）

#### 表 1：`GRPO-OPD (G=4, AdamW, base lr=6e-4, clip=4.0)` — 8 Seeds 完整对照（$M=54$ 统一 BH-FDR）

| 方法（均与 `Base(1)` 同 8 种子 `0..7` 配对） | Early 均值 ($\Delta$) | Early $p$ / BH-$q$ | Late 均值 ($\Delta$) | Late $p$ / BH-$q$ | 真 s1200 | 机制裁决 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Base(1)`（`lr=6e-4, b2=0.999`） | `66.97%` | — | `70.19%` | — | `71.01%` | 基准 |
| `RawRand(U0.5, 1)`（Exp 6） | `66.69% (-0.28%)` | `0.4577 / 0.6028` | `70.47% (+0.28%)` | `0.5821 / 0.7099` | `70.71%` | 无统计效应 |
| `Paper-KL`（Exp 6） | `66.61% (-0.36%)` | `0.3294 / 0.4561` | `70.30% (+0.11%)` | `0.8739 / 0.9438` | `71.14%` | 无统计效应 |
| `Paper-KL-Shuf`（Exp 6） | `66.71% (-0.26%)` | `0.5373 / 0.6747` | `71.23% (+1.04%)` | `0.0676 / 0.1289` | `71.35%` | 无统计效应 |
| **`NormIBV-AdamW(0.5)`（Exp 6，补回中位步长）** | **`66.92% (-0.05%)`** | **`0.9030 / 0.9554`** | **`70.14% (-0.04%)`** | **`0.9377 / 0.9554`** | **`69.86%`** | **直接否证坐标选择性阻尼！** |
| `IBV-AdamW(0.5, b2=0.999)`（Exp 6） | `68.84% (+1.87%)` | `0.0026 / 0.0140` | `71.58% (+1.39%)` | `0.1014 / 0.1766` | `72.06%` | 接近 `0.8× lr` |
| `IBV+RolloutTemp`（Exp 6） | `69.08% (+2.11%)` | `0.0003 / 0.0023` | `71.44% (+1.25%)` | `0.0850 / 0.1531` | `71.60%` | 介于 `0.8×` 与 `0.6× lr` |
| `Base(lr=6e-4, b2=0.99)`（Exp 13 匹配 $\beta_2$） | `66.86% (-0.11%)` | `0.7691 / 0.8652` | `70.27% (+0.09%)` | `0.8657 / 0.9438` | `70.71%` | 仅改 $\beta_2$ 无效 |
| `IBV-AdamW(0.5, b2=0.99)`（Exp 13 匹配 $\beta_2$） | `68.88% (+1.90%)` | `0.0022 / 0.0130` | `72.11% (+1.92%)` | `0.0074 / 0.0266` | `72.35%` | 匹配 $\beta_2$ 下 Late 略升 |
| `Base(lr=6e-4, warmup=100)`（Exp 13） | `67.55% (+0.58%)` | `0.2195 / 0.3293` | `71.36% (+1.17%)` | `0.1322 / 0.2099` | `71.81%` | 仅 100 步 warmup 较弱 |
| **`Base(0.8×lr = 4.8e-4)`（Exp 13）** | **`68.63% (+1.66%)`** | **`0.0086 / 0.0291`** | `71.04% (+0.86%)` | `0.2536 / 0.3702` | `71.73%` | **接近 `IBV-AdamW`** |
| **`Base(0.6×lr = 3.6e-4)`（Exp 13）** | **`69.58% (+2.61%)`** | **`0.0010 / 0.0079`** | `71.96% (+1.78%)` | `0.0628 / 0.1256` | `72.13%` | **Early 超过 `IBV`；Late 略低于 `IBV(b2=0.99)`** |
| **`Base(0.4×lr = 2.4e-4)`（Exp 13）** | **`70.11% (+3.14%)`** | **`0.0001 / 0.0023`** | **`72.39% (+2.20%)`** | **`0.0169 / 0.0435`** | **`72.56%`** | **与 `Wiener-IBV` 高度接近（真 s1200 更高）** |
| `Wiener-IBV(c=0.5, b2=0.99)`（Exp 12B） | `69.99% (+3.02%)` | `0.0002 / 0.0023` | `72.22% (+2.04%)` | `0.0379 / 0.0820` | `72.35%` | **GRPO 侧与 `Base(0.4×lr)` 无实质区分** |
| `Wiener-IBV(c=1.0, b2=0.99)`（Exp 12B） | `70.25% (+3.28%)` | `<0.0001 / 0.0023` | `72.18% (+1.99%)` | `0.0244 / 0.0576` | `72.00%` | **GRPO 侧与 `Base(0.4×lr)` 无实质区分** |

#### 表 2：`Tight-Clip Full-RKL (GKD, AdamW, base lr=1.5e-3, clip=1.5)` — 8 Seeds 完整对照（$M=54$ 统一 BH-FDR）

| 方法 | 对照基线 | Early 均值 ($\Delta$) | Early $p$ / BH-$q$ | Late 均值 ($\Delta$) | Late $p$ / BH-$q$ | 真 s1200 | 机制裁决 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Base(1)`（`lr=1.5e-3, b2=0.999`） | — | `68.42%` | — | `82.47%` | — | `82.60%` | 基准 |
| `Const(0.75)`（Exp 6） | `b2=0.999` | `68.60% (+0.18%)` | `0.6887 / 0.8084` | `82.21% (-0.26%)` | `0.7438 / 0.8546` | `82.30%` | 排除纯 0.75 缩放混淆 |
| `RawRand(U0.5, 1)`（Exp 6；与下行同臂仅差裁剪） | `b2=0.999` | `68.64% (+0.23%)` | `0.4765 / 0.6126` | `81.43% (-1.04%)` | `0.1284 / 0.2099` | `82.41%` | 无显著增益（与 `NormRand` 合并解读） |
| `NormRand(U2/3, 4/3)`（Exp 6；$= \frac{4}{3}$ RawRand） | `b2=0.999` | `68.91% (+0.49%)` | `0.1239 / 0.2090` | `82.51% (+0.04%)` | `0.9715 / 0.9715` | `82.66%` | 无显著增益（非独立于 `RawRand`） |
| `AnnealRand-Cos(400)`（Exp 6） | `b2=0.999` | `68.47% (+0.05%)` | `0.9247 / 0.9554` | `82.02% (-0.45%)` | `0.5916 / 0.7099` | `82.60%` | 无显著增益 |
| **`Base(lr=1.5e-3, warmup=100)`（Exp 13）** | `b2=0.999` | **`69.62% (+1.21%)`** | **`0.0157 / 0.0424`** | **`81.83% (-0.64%)`** | **`0.1948 / 0.3006`** | **`82.36%`** | **最便宜的 Early–Late 权衡优胜基线！** |
| `Base(0.8×lr = 1.2e-3)`（Exp 13） | `b2=0.999` | `69.44% (+1.02%)` | `0.0361 / 0.0813` | `80.21% (-2.26%)` | `0.0245 / 0.0576` | `80.89%` | 降 LR 早期稳但后期慢 |
| **`Base(0.6×lr = 9e-4)`（Exp 13）** | `b2=0.999` | **`70.34% (+1.92%)`** | **`0.0095 / 0.0301`** | **`79.51% (-2.96%)`** | **`0.0153 / 0.0424`** | **`79.16%`** | **与 `IBV-AdamW` 高度重合** |
| `IBV-AdamW(0.5)`（Exp 6） | `b2=0.999` | `70.33% (+1.91%)` | `0.0035 / 0.0159` | `79.30% (-3.17%)` | `0.0029 / 0.0140` | `78.71%` | 与 `Base(0.6×lr)` 高度重合 |
| `Wiener-IBV(c=0.5, b2=0.98)`（Exp 12B） | `b2=0.999`（见下注†） | `71.47% (+3.05%)` | `0.0002 / 0.0023` | `79.12% (-3.34%)` | `0.0054 / 0.0210` | `79.73%` | 早期强但后期显著退化（未测 `0.4×lr` 配对） |
| `Wiener-IBV(c=0.5)+JSD2RKL (b2=0.98)`（Exp 12B） | `b2=0.999`（见下注†） | `72.35% (+3.93%)` | `0.0002 / 0.0023` | `80.13% (-2.34%)` | `0.0105 / 0.0315` | `80.35%` | 早期最高但后期显著退化 |
| **`JSD-to-RKL(400)`（Exp 6）** | `b2=0.999` | `69.14% (+0.72%)` | `0.0692 / 0.1289` | **`83.64% (+1.17%)`** | `0.2748 / 0.3905` | **`84.79%`** | **两端均不吃亏且 s1200 全场最高（$n=8$ 未达显著）** |
| `IBV-JSD2RKL`（Exp 6） | `b2=0.999` | `71.41% (+3.00%)` | `0.0014 / 0.0096` | `81.69% (-0.77%)` | `0.3482 / 0.4701` | `81.15%` | 早期强、后期略逊于 `JSD-to-RKL` |
| `IBV-Anneal+JSD2RKL`（Exp 6B，见下注‡） | `b2=0.999`（硬编码） | `70.69% (+2.27%)` | `0.0053 / 0.0210` | `81.26% (-1.21%)` | `0.0426 / 0.0885` | `82.08%` | 后期仍有轻微滞后 |
| `IBV-Anneal+JSD2RKL (b2=0.95)`（Exp 9C，不入上族） | **匹配 `Base(b2=0.95)`** | `71.21% (+2.48%)` | `0.0027`（未入 54 族） | `81.04% (-0.50%)`（s1000 `-3.86%`） | `0.4686` | `82.99%` | 低于 `JSD-to-RKL`（`84.79%`）；匹配 Late 为负 |

> *表 2 溯源注*：
> - **†（$\beta_2=0.98$ 匹配复核）**：上述两行 `Wiener-IBV` 在 $M=54$ 统一族内与 `Base(1, b2=0.999)` 比较（$\beta_2$ 未匹配）。若改与 Exp 9C 同 8 种子 `0..7` 的**精确匹配基线 `Base(1, b2=0.98)`**（Early `68.03%`, Late `82.42%`, 真 s1200 `82.65%`）直接配对，结果为：`Wiener-IBV(c=0.5)` Early **`+3.44%` ($p<0.0001$)** / Late **`-3.29%` ($p=0.0035$)**；`Wiener-IBV+JSD2RKL` Early **`+4.32%` ($p<0.0001$)** / Late **`-2.29%` ($p=0.0101$)**——结论完全不变。
> - **‡（Exp 6B 溯源缺口）**：`exp6_8seed_validation.json` 中 `IBV-Anneal+JSD2RKL` 的 `cfg` 字典仅记录了 `{"suite", "method", "seed"}`，其 `lr=1.5e-3, max_grad_norm=1.5, b1=0.9, b2=0.999` 系硬编码于源码，无法仅凭 JSON `cfg` 自动核验。

> **关键结论**：
> 1. 在 **GRPO** 上，`IBV-AdamW` (`+1.87% / +1.39%`) 与 `Base(0.8×lr)` 接近，`Wiener-IBV` (`+3.02%~+3.28% / +1.99%~+2.04%`) 与 `Base(0.4×lr)` (`+3.14% / +2.20%`, 真 s1200 `72.56%`) 高度接近，而 `NormIBV` 归零（`-0.05%`）。
> 2. 在 **Full-RKL (GKD)** 上，`IBV-AdamW` (`+1.91% / -3.17%`) 与 `Base(0.6×lr)` (`+1.92% / -2.96%`) 高度重合（注：`Wiener-IBV` 的 `+3.05% / -3.34%` 尚未与 `0.4×/0.5× lr` 做配对）。更有实操价值的是：**最便宜的 `Base(warmup=100)`（Early `+1.21%`, Late `-0.64%`, s1200 `82.36%`）在 Early–Late 权衡上明显优于静态 `IBV` / `Wiener`**，而 **`JSD-to-RKL(400)`（Early `+0.72%`, Late `+1.17%`, s1200 `84.79%`）在两端都不吃亏**。

---

### 2.2 其它核查项的实证状态（全量诚实呈现）

1. **纯随机加权胜率校准**：
   - 37 组正常 On-Policy+Clip 对比：`Early Mean > 0` 仅 **`15/37 (40.5%)`**（均值 **`-0.03%`**），`Peak > 0` 为 **`33/37 (89.2%)`**；
   - 9 组故意负对照（Sub-EoS / Off-Policy / HighEps）：`Early Mean > 0` 为 **`3/9 (33.3%)`**（均值 `-0.37%`），`Peak > 0` 已高达 **`7/9 (77.8%)`**！
   - *独立性注*：上述 37 臂实际对应 **21 个独立基线配置**（含 16 对共享 RNG 流的 `RawRand`/`NormRand` 近似重复，配对内符号一致 `15/16`）；9 组负对照含 4 对重复，有效独立观测约 **5 个**（实际约 `~21 vs ~5` 的校准对比）。无论按臂数还是独立配置计，在 5 个噪声检查点上取 `max` 本身都有很高假阳性率，微缩平台上纯随机加权无显著平均增益。
2. **Exp 7 $a$-扫描真实数据（$n=4$，均值归一）**：
   - `a=0.00`: `67.09% / 77.82%`；`a=0.25`: `67.94% / 79.55%`；`a=0.50`: `68.39% / 81.20%`；`a=0.75`: `68.06% / 81.90%`；**`a=1.00`（不加权）**: **`68.36% / 81.40%`**。
   - **修正结论**：实证只支持“$a \le 0.25$ 明显有害，$a \ge 0.50$ 后与不加权打平”，**不支持“0.5 是内部最优膝点”**。
3. **Exp 8 HVP 实测预条件锐度与曲率（$n=4$，均值 ± SE）**：
   - 实测 $\eta\lambda_{\max}(P_k H_k)$：`AdamW (lr=1.5e-3)` 在 s50/s100/s350 为 **`19.5±3.4 / 19.2±2.5 / 25.8±7.5`**（低于理想 GD 动量阈值 `38`）；`RMSprop (lr=7e-4)` 为 **`26.6±2.8 / 14.8 / 11.6`**（高于理想无动量阈值 `2`，且不能仅用 s50 的 $1.59\times$ 无偏置修正解释）。
   - 原始曲率 $\lambda_{\max}(H)$：在 `AdamW s100` 上，`RawRand (126.5±38.6)` 与 `NormRand (124.7±36.9)` 相对 `Base (146.6±19.7)` 落于 1 倍标准误内；仅 `IBV-AdamW`（s50 `75.2±7.9` vs `142.9±27.1`，s100 `91.2±6.8`）与 `RMSprop s50 RawRand`（`114.7±22.7` vs `244.0±25.0`）差异超出误差棒，且到 **s350 时 `IBV-AdamW` 的原始曲率优势已完全消失（`191.6±61.0` vs `Base 189.5±59.1`）**。由于 Exp 13 未补测 `Base(0.6×/0.4× lr)` 的 HVP，**上述早期瞬态曲率下降与“有效步长收缩带来的早期轨迹差异”完全一致，不能独立归因于持续的结构性坐标阻尼**。
4. **Exp 9B + Exp 13 优化器扫频**：
   - `SGD`（6 档 `0.002..0.5`）全线失效；`GlobalNormSGD`（`0.002, 0.006`）均值收益 `+0.03% / -0.04%`；
   - **`Lion` 4 档扫频（Exp 13，`lr ∈ {1e-4, 3e-4, 6e-4, 1.2e-3}`, $n=4$）**：`NormRand` 在全部 4 档 Early(50–500) 均为 `0` 或负（`-0.01%`, `-0.51% [p=0.0443]`, `-1.27% [p=0.0442]`, `-1.49%`；已核对 `3e-4` 与 `6e-4` 逐 seed 差分数组完全不同，`p` 值接近纯属巧合）；仅在极高不稳定学习率 `1.2e-3`（`Base` 崩至 `73.68%`）的 s1000 出现 `+9.88% (p=0.032)`。
5. **Shuffle Null 合并统计（跨越 Exp 2 / 6 / 10B / 12A 全部 20 个 `Paper vs Shuffle` 臂）**：
   - Exp 2（12 臂，$n=3$）：`Paper - Shuf` 早期均值 **`-0.72%`**（`7/12` 为负，主要被 `Paper-TeacherP` 在 `Full-RKL` 下 `-4.08% / -3.21%` 的严重偏置拉低）；
   - 全部 20 臂汇总：Early 均值 `-0.39%`（`11/20` 为负，标称符号检验 $p=0.824$），Late 均值 `-0.10%`（`8/20` 为负，标称符号检验 $p=0.503$）。*注：这 20 臂在各自实验内部共享种子与基线（如 Exp 2 的 12 臂共享 3 种子、Exp 12A 的 4 臂共享 6 种子），并非 20 次严格独立观测，符号检验 $p$ 值仅作方向性参考。*
6. **Exp 11 & Exp 12A 准确口径**：
   - **Exp 11B 变长掩码（$n=6$）**：`SeqMean-Base` 相对 `TokMean-Base` 为 Early `-1.12% (p=0.127)`；在其上加随机权重 `SeqMean-Rand vs SeqMean-Base` 仅再降 **`-0.30% (p=0.502)`**（`TokMean-VarLenIBV vs TokMean-Base` 为 Early `+2.34% (p=0.0002)`，未排除全局步长收缩混淆）。
   - **Exp 12A Cosine LR（$n=6$）**：`Cosine Base` Late = `80.56%`，`Cosine AnnealRand(400)` Late = `81.17%`（`+0.61%, p=0.31`），但**均低于常 LR 基线 `82.62%`**。
   - **Exp 3 全部为 $n=3$ 无 $p$ 值探索趋势**（`H3_clip_1.5_tight` 的 `Const(0.75)` EarlyMean 为 `+0.03%`，`NormRand` EarlyMean 为 `+0.58%`、EarlyPeak 为 `+2.27%`）。

![Exp 8 HVP 曲率与 Exp 9 审计](figures/fig11_exp8_hvp_and_exp9_lion_sgd.png)

![Exp 11 形状不变性与 Exp 10B Zipf 跨领域](figures/fig12_exp11_shapes_varlen_and_exp10b_zipf.png)

---

## 三、对位当前平台的真机 GPU 实验方案与 CCF-A 升维路线

结合已确认的平台配置（**GKD Teacher Top-256 截断重归一化 + `w.sum()` 归一化 + 小 batch size + 调大 `lr` 已测变差**），按投入产出比排序如下：

### P0：最小算力排雷对照（500 步 × 2–3 seeds）
- **无需再跑 `Const(0.75)`**（`w.sum()` 归一化已严格消除 $\mu_w$ 缩放混淆）。
- **最优先跑 `Base(1)` @ 调小 `lr`（`0.75× / 0.6× / 0.5×`，对位 $\sqrt{B}$ 小批标度）+ `Base(1)` @ `50–100 step warmup`**，与 `w.sum()` 版 `[0.5, 1)` 同场对比：
  - 若 `Base(0.6×~0.75× lr)` 或 `warmup` 追平/反超 `[0.5, 1)` $\implies$ 说明短步数 `+2.x%` 是小 batch 偏大 LR 下的有效步长收缩效应；
  - 若**调大 `lr` 不行、调小 `lr` 与 `warmup` 也不行，且多 seed 下 `[0.5, 1)` 依然稳赢 `+2.x%`** $\implies$ 证实大模型尺度存在超出标量 LR 的真现象，立刻进入 P1 审计。

### P1：CCF-A 审计型论文的决定性对照（需对齐总 rollout token 预算）
- 在 1.5B–3B 学生模型（比 7B 快 `5–8×`，可在有限卡上通过梯度累积**真正对齐原论文的大 `batch_size` 与总 token 预算**）上，对复现的 4–5 篇 OPD 论文跑 **`Paper-Method` vs `Paper-Method-Shuf`（批内有效 token 随机打乱）**，同时汇报 **短步数（300–500）与长步数（1000–2000）**。

### P2：调 LR 绝对替代不了的“损失几何级”方法创新（重点测 1000+ 步！）
若想冲击方法型或“审计 + 解法”一体型 CCF-A，直接把 **Teacher Top-256 截断重归一化** 升级为 **257 桶精确尾质量 KL + `JSD-to-RKL` 退火**（已在 [opd_optimizers_and_weights.py](opd_optimizers_and_weights.py) 封装为 `TopK257BucketGKDLoss` 并通过单元测试）：

```python
from opd_optimizers_and_weights import TopK257BucketGKDLoss

# 前 30% 步数用 257 桶对称 JSD (beta=0.5)，后余弦退火到 257 桶 Reverse KL (beta=1.0)
# 需传入教师全词表 log_softmax 后取出的 top256_logp（不是截断后再 log_softmax 的值！）
gkd_loss_fn = TopK257BucketGKDLoss(beta_start=0.5, beta_end=1.0, jsd_anneal_steps=int(0.3 * total_steps))
tok_loss = gkd_loss_fn(student_logits, teacher_topk_idx, teacher_topk_logp, step=global_step)  # [B, L]
loss = (tok_loss * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)  # Token-Mean (Dr.GRPO)
```

---

### 附：仓库文件清单
- **SymPy 18 项零残差符号证明套件**（18/18 通过）：[symbolic_formal_proofs.py](symbolic_formal_proofs.py)
- **即插即用 PyTorch 库**（含 `TopK257BucketGKDLoss`、`AnnealedTokenWeighter`、`IBVAdamW`、`NormIBVAdamW`、`Wiener-IBV`，7/7 单元测试通过）：[opd_optimizers_and_weights.py](opd_optimizers_and_weights.py)
- **数值定理验证脚本**：[verify_all_proofs.py](verify_all_proofs.py)、[verify_nonrealizable_bias_theorem.py](verify_nonrealizable_bias_theorem.py)
- **报告图表目录**：`figures/`（含 `fig1`、`fig7`、`fig9`、`fig10`、`fig11`、`fig12`、`fig13`）
