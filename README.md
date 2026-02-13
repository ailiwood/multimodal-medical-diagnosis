# CRPC预测模型

## 项目简介

本项目实现了一个针对去势抵抗性前列腺癌(CRPC)预测的多模态深度学习模型。该模型集成了临床数据、MRI影像和病理文本数据，通过先进的时序分析和跨模态注意力机制，为CRPC的早期检测和预后评估提供更精确的预测结果。

## 模型特点

- **多模态融合**：结合临床数据、时序MRI影像和病理文本信息
- **时序分析**：捕捉PSA动态变化与时序MRI影像变化特征
- **增强型MRI处理**：支持3D体积分析、ROI提取和质量评估
- **先进的注意力机制**：跨模态注意力和时序注意力机制
- **缺失值处理**：强大的缺失值处理和不规则时间点支持
- **不确定性估计**：提供预测结果的不确定性评估
- **置信度校准**：通过温度缩放进行预测概率校准

## 数据格式

### 临床数据
模型接受CSV格式的临床数据，包含以下主要类型的特征：
- **基本患者信息**：年龄、BMI等
- **PSA时序数据**：不同时间点的PSA测量值（1M、3M、6M、1Y等）
- **分级分期信息**：Gleason评分、TNM分期等
- **其他临床指标**：如前列腺体积、手术方式等

### MRI数据
模型支持处理多个时间点的MRI DICOM文件：
- **支持的时间点**：手术时("S")、术后1个月("1M")、3个月("3M")、6个月("6M")、1年("1Y")等
- **自动匹配**：能够智能匹配不规则命名的时间点文件夹
- **切片要求**：每个时间点至少需要3个切片，建议提供16-24个切片以获得最佳效果

### 病理文本数据
模型处理以下类型的病理文本信息：
- **病理类型**：如"腺癌"、"非腺癌"等
- **病理描述**：如"肉眼所见"和"检查结论"
- **免疫组化指标**：如P63、P504S、CK5/6等

## 安装与环境配置

### 安装依赖
```bash
# 安装基础依赖
pip install -r requirements.txt

# 安装放射组学特征提取需要的依赖（如需使用放射组学特征）
pip install -r radiomics_requirements.txt
```

### 数据准备
1. 准备CSV格式的临床数据文件，保存至`data/`目录
2. 准备MRI DICOM文件，按照患者ID组织，每个患者下设置时间点子目录
3. 确保所有病理文本信息已包含在CSV文件中

### MRI目录结构示例
```
/home/user/核磁数据/
  ├── 患者1/
  │   ├── S/           # 手术时
  │   │   └── *.DCM    # DICOM文件
  │   ├── 1M/          # 术后1个月
  │   │   └── *.DCM
  │   ├── 3M/          # 术后3个月
  │   │   └── *.DCM
  │   └── 6M/          # 术后6个月
  │       └── *.DCM
  ├── 患者2/
  │   ├── S/
  │   └── ...
  └── ...
```

## 模型运行

### 基本用法
```bash
python main.py --config config.yaml --mri_dir /path/to/mri_data --use_mri --use_text
```

### 常用参数
- `--config`：配置文件路径（默认为"config.yaml"）
- `--mri_dir`：MRI数据目录路径
- `--use_mri`：启用MRI模态
- `--use_text`：启用文本模态
- `--use_enhanced_mri`：启用增强型MRI处理
- `--use_temporal`：启用时序模型架构
- `--use_smote`：启用SMOTE类别平衡
- `--mri_mode`：MRI处理模式（choices: "original_only", "enhanced_only", "hybrid", "ensemble"）

### 先进功能参数
- `--use_feature_importance`：启用特征重要性加权
- `--use_calibration`：启用置信度校准
- `--use_hard_case_detection`：启用困难病例检测
- `--use_asymmetric_focal_loss`：启用非对称焦点损失
- `--use_cross_modal_attention`：启用跨模态注意力
- `--use_radiomics`：启用放射组学特征提取
- `--use_roi`：启用ROI提取
- `--use_patches`：启用自适应分块
- `--use_quality`：启用质量评估

### 配置文件示例
配置文件（config.yaml）包含模型详细配置，以下是主要部分：

```yaml
# 基本配置
seed: 42
project_name: "CRPC_Prediction"
run_name: "mri_temporal_model_sota"

# 核心模型设置
use_temporal: true
use_enhanced_mri: true
use_clinical_features: true
use_transformers: true

# 先进功能启用
use_feature_importance: true
use_calibration: true
use_hard_case_detection: true
use_asymmetric_focal_loss: true
use_cross_modal_attention: true
use_dynamic_threshold: true

# MRI处理设置
mri_mode: "hybrid"
use_roi: true
use_patches: true
use_quality: true
use_multi_scale: true
temporal_fusion: "transformer"

# 数据路径
data_path: "./data/data_new.csv"
mri_dir: "/home/user/核磁数据"

# 训练参数
epochs: 200
batch_size: 32
learning_rate: 1e-3
```

## 模型架构

### 整体架构
模型由以下关键组件构成：
1. **临床特征处理模块**：处理标准化后的临床数据
2. **PSA动态特征模块**：分析PSA随时间变化的模式
3. **MRI编码器**：处理3D体积MRI数据和时序变化
4. **文本编码器**：基于BERT的病理文本编码
5. **跨模态注意力机制**：整合不同模态信息
6. **时序注意力机制**：捕捉时间维度的变化模式
7. **预测头**：生成最终预测及不确定性估计

### 时序MRI处理
时序MRI处理支持以下功能：
- 多时间点MRI数据处理
- 3D体积分析和特征提取
- 自适应ROI提取
- 质量加权特征融合
- 自适应分块和多尺度分析
- 放射组学特征提取（如启用）

### 文本处理
文本处理基于多语言BERT模型（支持中文），包括：
- 病理报告段落编码
- 医学实体识别
- 注意力池化
- 段落重要性加权

## 模型性能与评估

模型性能可通过以下指标评估：
- **AUC（ROC曲线下面积）**
- **准确率（Accuracy）**
- **精确率（Precision）**
- **召回率（Recall）**
- **F1分数**
- **校准图（Calibration plot）**

模型的不确定性估计提供了预测结果的可信度评估，帮助医生识别需要更多关注的病例。

## 注意事项

1. MRI数据质量对模型性能有显著影响，确保提供高质量、一致的切片
2. 病理文本中的关键信息将被模型自动识别和加权
3. 时间点匹配具有一定容错能力，但建议使用标准命名（如"S"、"1M"、"3M"、"6M"、"1Y"）
4. 对于缺失的时间点或模态，模型具有鲁棒的缺失值处理能力
5. 配置中的`mri_mode`参数可以调整MRI处理策略，以平衡性能和内存消耗

