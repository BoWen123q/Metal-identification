## 第三章项目说明

本目录包含第三章实验代码、数据、模型权重、对比模型与结果分析脚本。

- 训练入口：`main_train.py`
- 核心模型：`model.py`
- 数据处理：`处理原始数据.py`、`UCR数据集处理.py`
- 实验脚本：`消融实验.py`

为方便上传到 GitHub 后快速了解结构，已整理每个文件的一句话说明：

# 第三章文件说明（逐文件）

> 说明：以下按当前目录结构逐文件给出简短用途说明，便于 GitHub 展示与项目交接。

## 根目录

- `main_train.py`：主训练脚本，负责训练、验证与测试流程。
- `model.py`：项目核心模型定义与前向计算逻辑。
- `README.md`：第三章目录入口说明文档。
- `UCR数据集处理.py`：UCR 数据集预处理与格式转换脚本。
- `处理原始数据.py`：原始时序数据清洗与标准化处理脚本。
- `消融实验.py`：用于执行不同模块配置的消融实验。

## checkpoints（训练好的模型权重）

- `checkpoints/ArticularyWordRecognition_best.pt`：ArticularyWordRecognition 数据集最优模型权重。
- `checkpoints/AtrialFibrillation_best.pt`：AtrialFibrillation 数据集最优模型权重。
- `checkpoints/BasicMotions_best.pt`：BasicMotions 数据集最优模型权重。
- `checkpoints/Cricket_best.pt`：Cricket 数据集最优模型权重。
- `checkpoints/DuckDuckGeese_best.pt`：DuckDuckGeese 数据集最优模型权重。
- `checkpoints/ERing_best.pt`：ERing 数据集最优模型权重。
- `checkpoints/FaceDetection_best.pt`：FaceDetection 数据集最优模型权重。
- `checkpoints/FingerMovements_best.pt`：FingerMovements 数据集最优模型权重。
- `checkpoints/HandMovementDirection_best.pt`：HandMovementDirection 数据集最优模型权重。
- `checkpoints/Heartbeat_best.pt`：Heartbeat 数据集最优模型权重。
- `checkpoints/LSST_best.pt`：LSST 数据集最优模型权重。
- `checkpoints/PenDigits_best.pt`：PenDigits 数据集最优模型权重。
- `checkpoints/StandWalkJump_best.pt`：StandWalkJump 数据集最优模型权重。

## dataset（数据与修正脚本）

- `dataset/fix_all_npz_labels.py`：批量修正 NPZ 标签映射/格式的工具脚本。
- `dataset/ArticularyWordRecognition/ArticularyWordRecognition.npz`：ArticularyWordRecognition 处理后数据文件。
- `dataset/AtrialFibrillation/AtrialFibrillation.npz`：AtrialFibrillation 处理后数据文件。
- `dataset/BasicMotions/BasicMotions.npz`：BasicMotions 处理后数据文件。
- `dataset/Cricket/Cricket.npz`：Cricket 处理后数据文件。
- `dataset/DuckDuckGeese/DuckDuckGeese.npz`：DuckDuckGeese 处理后数据文件。
- `dataset/ERing/ERing.npz`：ERing 处理后数据文件。
- `dataset/FaceDetection/FaceDetection.npz`：FaceDetection 处理后数据文件。
- `dataset/FingerMovements/FingerMovements.npz`：FingerMovements 处理后数据文件。
- `dataset/HandMovementDirection/HandMovementDirection.npz`：HandMovementDirection 处理后数据文件。
- `dataset/Heartbeat/Heartbeat.npz`：Heartbeat 处理后数据文件。
- `dataset/LSST/LSST.npz`：LSST 处理后数据文件。
- `dataset/PenDigits/PenDigits.npz`：PenDigits 处理后数据文件。
- `dataset/StandWalkJump/StandWalkJump.npz`：StandWalkJump 处理后数据文件。

## experiments_logs（实验日志）

- `experiments_logs/20260303_164020_log.txt`：一次训练/实验过程的控制台日志记录。

## utils（公共模块）

- `utils/attention.py`：注意力机制相关模块与运算。
- `utils/KANLayer.py`：KAN 层（Kolmogorov-Arnold Network）实现。
- `utils/revin.py`：RevIN 归一化/反归一化实现。
- `utils/wav_kan.py`：与小波/KAN 结合的功能模块。

## __pycache__（Python 缓存）

- `__pycache__/model.cpython-312.pyc`：`model.py` 的 Python 字节码缓存文件。

## 可视化及结果分析

- `可视化及结果分析/数据集划分.py`：数据集划分结果可视化脚本。
- `可视化及结果分析/混淆矩阵.py`：分类结果混淆矩阵绘制脚本。
- `可视化及结果分析/统计学检验.py`：实验结果统计显著性检验脚本。

## 对比模型

- `对比模型/Autoformer.py`：Autoformer 对比模型实现。
- `对比模型/CA-TCC.py`：CA-TCC 对比模型实现。
- `对比模型/FEDformer.py`：FEDformer 对比模型实现。
- `对比模型/Flowformer.py`：Flowformer 对比模型实现。
- `对比模型/PatchTST.py`：PatchTST 对比模型实现。
- `对比模型/ROCKET.py`：ROCKET 对比方法实现。
- `对比模型/simMTM.py`：simMTM 对比模型实现。
- `对比模型/TimesNEt.py`：TimesNet 对比模型实现（文件名为 TimesNEt）。
- `对比模型/TimesURL.py`：TimesURL 对比模型实现。
- `对比模型/TNC.py`：TNC 对比方法实现。
- `对比模型/TS2Ve.py`：TS2Vec 对比模型实现（文件名为 TS2Ve）。
- `对比模型/TST.py`：TST（Time Series Transformer）对比模型实现。

![image-20260303203535898](C:\Users\admin\AppData\Roaming\Typora\typora-user-images\image-20260303203535898.png)
