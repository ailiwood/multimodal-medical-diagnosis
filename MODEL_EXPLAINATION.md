# CRPC预测模型详细技术说明

本文档详细说明CRPC（去势抵抗性前列腺癌）预测模型的技术实现、数学原理及各个组件的工作机制。

## 目录
1. [多模态架构概览](#多模态架构概览)
2. [临床数据处理](#临床数据处理)
3. [MRI数据处理](#mri数据处理)
   - [增强型MRI处理](#增强型mri处理)
   - [时序MRI建模](#时序mri建模)
   - [放射组学特征提取](#放射组学特征提取)
4. [病理文本处理](#病理文本处理)
5. [PSA动态特征分析](#psa动态特征分析)
6. [跨模态注意力机制](#跨模态注意力机制)
7. [时序注意力机制](#时序注意力机制)
8. [特征重要性加权](#特征重要性加权)
9. [缺失值处理](#缺失值处理)
10. [Transformer架构](#transformer架构)
11. [损失函数与优化](#损失函数与优化)
    - [非对称焦点损失](#非对称焦点损失)
    - [动态阈值优化](#动态阈值优化)
12. [不确定性估计](#不确定性估计)
13. [置信度校准](#置信度校准)
14. [模型集成](#模型集成)
15. [评估指标](#评估指标)

## 多模态架构概览

本模型采用多模态架构，结合临床数据、MRI影像和病理文本，通过特定的处理流程和融合机制来预测CRPC。整体架构示意图：

```
临床数据 ──┐
            │
MRI影像 ────┼──→ 跨模态 ──→ Transformer ──→ MLP层 ──→ 预测头 ──→ 预测结果
            │    注意力       编码层           分类层       └──→ 不确定性估计
病理文本 ──┘
```

在前向传播过程中，模型执行以下步骤：

1. 对每种输入模态进行特定的预处理和特征提取
2. 通过跨模态注意力机制融合多模态特征
3. 应用Transformer层捕捉特征间的复杂关系
4. 使用MLP层对高维特征进行非线性变换
5. 生成最终预测及不确定性估计

模型数学表示为：

$$P(CRPC=1|X_{clinical}, X_{MRI}, X_{text}) = \sigma(f_\theta(X_{clinical}, X_{MRI}, X_{text}))$$

其中：
- $X_{clinical}$, $X_{MRI}$, $X_{text}$ 分别表示临床、MRI和文本模态输入
- $f_\theta$ 表示整个模型网络
- $\sigma$ 表示sigmoid激活函数
- $\theta$ 表示模型参数

## 临床数据处理

临床数据处理流程包括以下步骤：

1. **数据清洗**：处理缺失值、异常值和格式不一致的数据
2. **特征标准化**：对临床特征进行标准化处理
   $$z_i = \frac{x_i - \mu_i}{\sigma_i}$$
   其中 $\mu_i$ 和 $\sigma_i$ 分别是特征 $i$ 的均值和标准差

3. **特征适配**：通过线性层映射到目标维度
   $$X_{clinical}' = \text{ReLU}(\text{BN}(W_{adapter}X_{clinical} + b_{adapter}))$$
   其中 $W_{adapter}$ 和 $b_{adapter}$ 是可学习的权重和偏置，BN表示批量归一化

4. **特征重要性加权**：使用学习的重要性权重强调关键特征
   $$X_{clinical}'' = X_{clinical}' \odot \text{Importance}(X_{clinical}')$$
   其中 $\odot$ 表示逐元素乘法，Importance是一个学习函数，输出特征权重

## MRI数据处理

### 增强型MRI处理

增强型MRI处理模块实现了3D体积数据的处理，包括：

1. **3D卷积网络**：处理体积数据的3D卷积骨干网络
   $$F^{l+1} = \text{ReLU}(\text{BN}(\text{Conv3D}(F^l, W^l) + b^l))$$
   其中 $F^l$ 是第 $l$ 层的特征图，$W^l$ 和 $b^l$ 是卷积层的参数

2. **ROI提取**：自适应提取前列腺区域
   $$\text{ROI} = f_{roi}(F_{MRI})$$
   其中 $f_{roi}$ 是ROI定位网络

3. **质量评估**：对每个切片进行质量评分
   $$q_i = f_{quality}(F_{MRI,i})$$
   其中 $q_i$ 是第 $i$ 个切片的质量分数

4. **自适应分块**：将ROI区域分解为多个块
   $$\{p_1, p_2, ..., p_k\} = f_{patch}(\text{ROI})$$
   其中 $p_i$ 是第 $i$ 个块

5. **多尺度分析**：在多个尺度上提取特征
   $$F_{ms} = \text{Concat}(f_{s1}(F_{MRI}), f_{s2}(F_{MRI}), ..., f_{sn}(F_{MRI}))$$
   其中 $f_{si}$ 表示在第 $i$ 个尺度上的特征提取

数学上，MRI编码器的输出表示为：

$$E_{MRI} = f_{encoder}(X_{MRI})$$

其中 $f_{encoder}$ 是整个编码过程，$E_{MRI}$ 是提取的特征向量。

### 时序MRI建模

时序MRI建模捕捉不同时间点MRI扫描之间的关系：

1. **时间点映射**：将不同命名的时间点映射到标准化表示
   $$t_i = f_{map}(t_i')$$
   其中 $t_i'$ 是原始时间点名称，$t_i$ 是标准化表示

2. **时间嵌入**：将时间信息编码为嵌入向量
   $$e_t = f_{embed}(t)$$
   其中 $e_t$ 是时间点 $t$ 的嵌入向量

3. **时序融合**：使用Transformer架构融合不同时间点的特征
   $$F_{temporal} = \text{TransformerEncoder}(F_1 + e_1, F_2 + e_2, ..., F_n + e_n)$$
   其中 $F_i$ 是时间点 $i$ 的MRI特征，$e_i$ 是相应的时间嵌入

Transformer编码器采用多头自注意力机制计算时序关系：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

其中 $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$，$W_i^Q$, $W_i^K$, $W_i^V$ 和 $W^O$ 是可学习的参数矩阵。

### 放射组学特征提取

放射组学特征提取模块从MRI中提取高级统计和纹理特征：

1. **形状特征**：描述ROI的形状特性
   $$f_{shape} = \{Volume, Surface, Sphericity, ...\}$$

2. **纹理特征**：基于灰度共生矩阵(GLCM)、灰度游程矩阵(GLRLM)等提取纹理
   $$f_{texture} = \{Contrast, Correlation, Energy, Homogeneity, ...\}$$

3. **边缘特征**：描述肿瘤边缘特性
   $$f_{margin} = \{Sharpness, Irregularity, ...\}$$

4. **特定序列特征**：从不同MRI序列中提取特定特征
   $$f_{sequence} = \{T1Signal, T2Signal, DWISignal, ...\}$$

所有放射组学特征通过注意力机制进行融合：

$$F_{radiomics} = \text{AttentionFusion}(f_{shape}, f_{texture}, f_{margin}, f_{sequence})$$

## 病理文本处理

病理文本处理采用基于BERT的架构：

1. **分词与编码**：将文本转换为token序列并编码
   $$[t_1, t_2, ..., t_n] = \text{Tokenize}(X_{text})$$
   $$E = \text{BERT}([t_1, t_2, ..., t_n])$$
   其中 $E \in \mathbb{R}^{n \times d}$ 是token嵌入，$d$ 是嵌入维度

2. **医学实体识别**：识别并强调医学术语
   $$M = f_{entity}(E)$$
   其中 $M$ 是医学实体的权重矩阵

3. **注意力池化**：通过注意力机制聚合token表示
   $$\alpha = \text{softmax}(w^T\tanh(WE^T + b))$$
   $$E_{text} = E\alpha^T$$
   其中 $w$, $W$ 和 $b$ 是可学习参数，$\alpha$ 是注意力权重，$E_{text} \in \mathbb{R}^d$ 是文本特征向量

4. **段落重要性加权**：根据医学语境对不同段落加权
   $$E_{text}' = \sum_{i=1}^{m} w_i E_{text,i}$$
   其中 $w_i$ 是第 $i$ 个段落的重要性权重，$m$ 是段落数量

5. **适配器微调**：使用参数高效的适配器层进行微调
   $$E_{text}'' = E_{text}' + f_{adapter}(E_{text}')$$
   其中 $f_{adapter}$ 是适配器网络

## PSA动态特征分析

PSA动态特征分析模块捕捉PSA值随时间的变化模式：

1. **基本动态特征**：计算速度、加速度和倍增时间
   $$v_t = \frac{PSA_t - PSA_{t-1}}{t - (t-1)}$$
   $$a_t = \frac{v_t - v_{t-1}}{t - (t-1)}$$
   $$DT = \frac{\log(2) \cdot \Delta t}{\log(PSA_t / PSA_{t-1})}$$
   其中 $v_t$ 是时间 $t$ 的速度，$a_t$ 是加速度，$DT$ 是倍增时间

2. **最低点检测**：检测PSA的最低点（nadir）
   $$t_{nadir} = \arg\min_t PSA_t$$
   $$depth_{nadir} = \frac{PSA_0 - PSA_{nadir}}{PSA_0}$$
   其中 $t_{nadir}$ 是最低点时间，$depth_{nadir}$ 是最低点深度

3. **反弹检测**：检测PSA反弹
   $$bounce = \mathbf{1}\{(PSA_{t+1} > PSA_t) \wedge (PSA_{t+2} < PSA_{t+1})\}$$
   $$amplitude = \frac{PSA_{t+1} - PSA_t}{PSA_t}$$
   其中 $bounce$ 表示是否检测到反弹，$amplitude$ 是反弹幅度

4. **生长模式分析**：分析PSA的生长模式
   $$pattern = \arg\min_p \|PSA - f_p(t)\|^2$$
   其中 $p$ 表示不同的模式（线性、指数等），$f_p$ 是对应的函数形式

5. **激素抵抗检测**：检测对激素治疗的抵抗
   $$resistance = \mathbf{1}\{(PSA_{t+1} > PSA_t) \wedge (ADT_t = 1)\}$$
   其中 $ADT_t$ 表示时间 $t$ 是否在雄激素剥夺治疗中

6. **双指数模型**：使用双指数模型捕捉ADT反应
   $$PSA(t) = a \cdot e^{-bt} + c \cdot e^{dt}$$
   其中 $a$, $b$, $c$, $d$ 是模型参数

7. **统计特征**：计算PSA变化的统计特性
   $$variance = \frac{1}{n} \sum_{i=1}^{n} (PSA_i - \overline{PSA})^2$$
   $$linearity = \text{corr}(PSA, t)$$
   $$oscillation = \text{frequency}(PSA)$$
   其中 $variance$ 是方差，$linearity$ 是趋势线性度，$oscillation$ 是振荡频率

所有这些特征连接成PSA动态特征向量 $F_{PSA}$。

## 跨模态注意力机制

跨模态注意力机制用于整合不同模态的信息：

1. **特征投影**：将各模态特征投影到共同空间
   $$P_{clinical} = W_{clinical}F_{clinical} + b_{clinical}$$
   $$P_{MRI} = W_{MRI}F_{MRI} + b_{MRI}$$
   $$P_{text} = W_{text}F_{text} + b_{text}$$
   其中 $W$ 和 $b$ 是投影层参数

2. **模态存在掩码**：为缺失模态创建掩码
   $$M_i = \mathbf{1}\{\text{modality}_i \text{ is present}\}$$

3. **跨模态注意力**：计算模态间的注意力权重
   $$A_{ij} = \frac{\exp(f_{attn}(P_i, P_j))}{\sum_{k=1}^m \exp(f_{attn}(P_i, P_k)) \cdot M_k}$$
   其中 $f_{attn}$ 是注意力评分函数，$A_{ij}$ 是模态 $i$ 对模态 $j$ 的注意力权重

4. **信息聚合**：聚合加权的跨模态信息
   $$F_{integrated} = \sum_{j=1}^m A_{ij} \cdot P_j \cdot M_j$$

5. **不确定性加权**：根据模态的不确定性调整权重
   $$w_i = \frac{1/u_i}{\sum_{j=1}^m 1/u_j}$$
   其中 $u_i$ 是模态 $i$ 的不确定性估计

最终，跨模态特征表示为：

$$F_{cross} = \text{LayerNorm}(F_{integrated} + \lambda \cdot F_{original})$$

其中 $\lambda$ 是残差连接强度，LayerNorm是层归一化。

## 时序注意力机制


1. **时序编码**：对不同时间点的特征进行编码
   $$F_t' = F_t + PE_t$$
   其中 $PE_t$ 是位置编码，使用正弦余弦函数计算：
   
   $$PE_{(pos,2i)} = \sin(pos/10000^{2i/d_{model}})$$
   $$PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_{model}})$$

2. **自注意力计算**：计算时间序列的自注意力
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
   
   这里的 $Q$, $K$, $V$ 都是时序特征的不同线性变换

3. **时序掩码**：处理缺失的时间点
   $$\text{mask}_{ij} = \begin{cases}
   0, & \text{if time point } j \text{ is missing} \\
   1, & \text{otherwise}
   \end{cases}$$
   
   这个掩码应用于注意力分数：
   
   $$\text{Attention}(Q, K, V, \text{mask}) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + \log(\text{mask})\right)V$$

4. **时间相关性加权**：根据时间点的间隔调整注意力权重
   $$w_{ij} = f(\Delta t_{ij})$$
   其中 $\Delta t_{ij}$ 是时间点 $i$ 和 $j$ 之间的时间间隔，$f$ 是一个随时间间隔衰减的函数

## 特征重要性加权


1. **重要性网络**：使用神经网络学习特征重要性
   $$w = \sigma(W_2\text{ReLU}(W_1x + b_1) + b_2)$$
   其中 $\sigma$ 是sigmoid激活函数，将重要性约束在[0,1]范围内，$W_1$, $W_2$, $b_1$, $b_2$ 是可学习参数

2. **加权特征**：应用重要性权重
   $$x' = x \odot w$$
   其中 $\odot$ 表示逐元素乘法

3. **正则化**：使用稀疏性正则化鼓励模型选择重要特征
   $$\mathcal{L}_{reg} = \lambda \|w\|_1$$
   其中 $\lambda$ 是正则化强度

## 缺失值处理


1. **缺失标志**：为每个特征创建缺失标志
   $$m_i = \mathbf{1}\{x_i \text{ is missing}\}$$

2. **特殊值填充**：使用特殊值(-1)填充缺失值
   $$x_i' = \begin{cases}
   x_i, & \text{if } m_i = 0 \\
   -1, & \text{if } m_i = 1
   \end{cases}$$

3. **缺失值注意力**：使用注意力机制处理缺失值
   $$\alpha = \text{softmax}(f_{attn}(x', m))$$
   $$x_{attended} = \sum_{i=1}^n \alpha_i \cdot x_i' \cdot (1-m_i)$$
   
   其中 $f_{attn}$ 是注意力评分函数，$\alpha$ 是注意力权重

4. **残差连接**：结合原始特征和注意力处理后的特征
   $$x_{final} = x' + \gamma \cdot x_{attended}$$
   其中 $\gamma$ 是残差连接强度

## Transformer架构


1. **多头自注意力**：多头自注意力允许模型同时关注不同的特征子空间
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O$$
   其中：
   $$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$
   
   $W_i^Q \in \mathbb{R}^{d_{model} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{model} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{model} \times d_v}$ 和 $W^O \in \mathbb{R}^{hd_v \times d_{model}}$ 都是投影矩阵。

2. **前馈网络**：对注意力输出应用非线性变换
   $$\text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2$$
   其中 $W_1$, $W_2$, $b_1$, $b_2$ 是可学习参数

3. **层归一化**：每个子层使用层归一化
   $$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
   其中 $\mu$ 和 $\sigma$ 是均值和标准差，$\gamma$ 和 $\beta$ 是可学习参数

4. **残差连接**：每个子层使用残差连接
   $$x = x + \text{Dropout}(\text{SubLayer}(x))$$

5. **位置编码**：添加位置信息
   $$x = x + \text{PositionalEncoding}(x)$$

## 损失函数与优化

### 非对称焦点损失


$$\mathcal{L}_{AFL} = -\alpha_{pos} \cdot (1-p)^{\gamma_{pos}} \cdot y \cdot \log(p) - \alpha_{neg} \cdot p^{\gamma_{neg}} \cdot (1-y) \cdot \log(1-p)$$

其中：
- $p$ 是模型预测的概率
- $y$ 是真实标签（0或1）
- $\alpha_{pos}$ 和 $\alpha_{neg}$ 是正负类的权重系数
- $\gamma_{pos}$ 和 $\gamma_{neg}$ 是正负类的聚焦参数

这种非对称设置允许对正负样本施加不同程度的关注：
- $\gamma_{pos} > \gamma_{neg}$：更关注难分类的正样本
- $\alpha_{pos} > \alpha_{neg}$：给予正样本更高的权重

损失函数还包括不确定性加权：

$$\mathcal{L}_{total} = \mathcal{L}_{AFL} \cdot (1 + \lambda \cdot u)$$

其中 $u$ 是预测的不确定性，$\lambda$ 是权重系数。

### 动态阈值优化


1. **阈值搜索**：在验证集上搜索最佳阈值
   $$\tau^* = \arg\max_\tau F_\beta(\tau)$$
   其中 $F_\beta$ 是F-score度量，定义为：
   $$
   F_\beta = (1+\beta^2) \cdot \frac{\text{precision} \cdot \text{recall}}{\beta^2 \cdot \text{precision} + \text{recall}}
   $$
   
   
2. **动态调整**：在训练过程中动态调整阈值
   $$\tau_{t+1} = \tau_t + \eta \cdot (F_\beta(\tau_t + \delta) - F_\beta(\tau_t - \delta))$$
   其中 $\eta$ 是学习率，$\delta$ 是扰动量

3. **阈值平滑**：使用指数移动平均平滑阈值变化
   $$\tau_{smooth} = \beta \cdot \tau_{smooth} + (1-\beta) \cdot \tau_{t+1}$$
   其中 $\beta$ 是平滑系数

## 不确定性估计


1. **认知不确定性（epistemic uncertainty）**：源于模型参数的不确定性
   $$u_{epi} = \text{Var}_{MC}[f_\theta(x)]$$
   
   使用Monte Carlo Dropout采样计算：
   $$u_{epi} \approx \frac{1}{T} \sum_{t=1}^T f_{\theta_t}(x)^2 - \left(\frac{1}{T} \sum_{t=1}^T f_{\theta_t}(x)\right)^2$$
   其中 $\theta_t$ 是第 $t$ 次前向传播中随机应用dropout后的模型参数

2. **偶然不确定性（aleatoric uncertainty）**：固有的数据噪声
   $$u_{ale} = f_\sigma(x)^2$$
   其中 $f_\sigma$ 是模型的不确定性输出头

3. **总不确定性**：两种不确定性的组合
   $$u_{total} = u_{epi} + u_{ale}$$

4. **硬病例检测**：识别高不确定性的困难样本
   $$\text{hardcase} = \mathbf{1}\{u_{total} > \tau_{hard}\}$$
   其中 $\tau_{hard}$ 是硬病例阈值

## 置信度校准


1. **温度缩放**：使用温度参数调整logits
   $$p(y|x) = \sigma(f_\theta(x) / T)$$
   其中 $T$ 是温度参数，$\sigma$ 是sigmoid函数

2. **最优温度**：通过最小化验证集上的负对数似然找到最优温度
   $$T^* = \arg\min_T -\sum_{i=1}^n [y_i \log(p_i) + (1-y_i)\log(1-p_i)]$$
   其中 $p_i = \sigma(f_\theta(x_i) / T)$

3. **校准评估**：使用期望校准误差(ECE)评估校准质量
   $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{n} |acc(B_m) - conf(B_m)|$$
   其中 $B_m$ 是第 $m$ 个置信度区间的样本集，$acc(B_m)$ 是准确率，$conf(B_m)$ 是平均置信度

## 模型集成


1. **检查点集成**：组合训练过程中不同检查点的模型
   $$p_{ensemble} = \sum_{i=1}^k w_i \cdot p_{\theta_i}(y|x)$$
   其中 $w_i$ 是第 $i$ 个模型的权重，$p_{\theta_i}(y|x)$ 是其预测

2. **加权策略**：基于验证性能确定模型权重
   $$w_i = \frac{\exp(S_i / \tau)}{\sum_{j=1}^k \exp(S_j / \tau)}$$
   其中 $S_i$ 是模型 $i$ 在验证集上的性能分数，$\tau$ 是温度参数

3. **不确定性感知集成**：根据不确定性调整模型权重
   $$w_i' = w_i \cdot (1 - u_i) / \sum_{j=1}^k w_j \cdot (1 - u_j)$$
   其中 $u_i$ 是模型 $i$ 的不确定性估计

## 评估指标


1. **AUC（ROC曲线下面积）**：
   $$\text{AUC} = \frac{\sum_{i \in \text{positives}} \sum_{j \in \text{negatives}} \mathbf{1}\{f(x_i) > f(x_j)\}}{|\text{positives}| \cdot |\text{negatives}|}$$

2. **准确率（Accuracy）**：
   $$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

3. **精确率（Precision）**：
   $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

4. **召回率（Recall）**：
   $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

5. **F1分数**：
   $$\text{F1} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

6. **校准图（Calibration plot）**：显示预测概率与实际频率的关系

---

