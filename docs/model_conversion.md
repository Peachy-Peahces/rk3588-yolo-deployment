# 模型转换教程

> 更新时间：2026-05-28
> 目标：将YOLOv8 PyTorch模型转换为RKNN格式，支持INT8量化

---

## 一、转换流程概览

```
PyTorch (.pt) → ONNX (.onnx) → RKNN (.rknn)
       ↓                ↓                  ↓
   YOLOv8训练     中间格式           RK3588专用格式
```

### 为什么需要转换？
- **PyTorch模型**：训练框架，无法直接部署到RK3588 NPU
- **ONNX格式**：跨框架中间表示，便于优化和转换
- **RKNN格式**：瑞芯微专用格式，支持NPU加速推理

---

## 二、详细转换步骤

### 2.1 Step 1: PyTorch → ONNX

#### 方法A：使用Ultralytics官方导出（推荐）
```python
from ultralytics import YOLO

# 加载YOLOv8预训练模型
model = YOLO('yolov8n.pt')

# 导出为ONNX格式
model.export(
    format='onnx',       # 导出格式
    opset=12,            # ONNX opset版本（RKNN支持12）
    simplify=True,        # 使用onnx-simplifier简化模型
    dynamic=False,        # 禁用动态输入（RKNN不支持）
    imgsz=(640, 640)    # 输入尺寸
)

# 输出：yolov8n.onnx
```

#### 方法B：手动导出（自定义层）
```python
import torch
from models.experimental import attempt_load
import onnx
import onnxsim

# 加载模型
model = attempt_load('yolov8n.pt', device='cpu')
model.eval()

# 创建虚拟输入
dummy_input = torch.randn(1, 3, 640, 640)

# 导出ONNX
torch.onnx.export(
    model,
    dummy_input,
    'yolov8n.onnx',
    opset_version=12,
    input_names=['images'],
    output_names=['output'],
    dynamic_axes=None  # RKNN不支持动态轴
)

# 简化ONNX模型
model_onnx = onnx.load('yolov8n.onnx')
model_simp, check = onnxsim.simplify(model_onnx)
onnx.save(model_simp, 'yolov8n_sim.onnx')
```

### 2.2 Step 2: ONNX → RKNN（量化可选）

#### 完整转换脚本（`convert_yolov8_to_rknn.py`）
```python
import numpy as np
from rknn.api import RKNN

# 初始化RKNN对象
rknn = RKNN(verbose=True)

# 配置模型输入
print('--> Config model')
rknn.config(
    mean_values=[[0, 0, 0]],      # 归一化均值
    std_values=[[255, 255, 255]], # 归一化标准差
    target_platform='rk3588',       # 目标平台
    quantized_dtype='asymmetric_quantized-8',  # INT8量化
    quantized_algorithm='normal',    # 量化算法
    optimization_level=3             # 优化等级（0-3）
)
print('Done')

# 加载ONNX模型
print('--> Loading ONNX model')
ret = rknn.load_onnx(
    model='yolov8n_sim.onnx',
    inputs=['images'],
    input_size_list=[[1, 3, 640, 640]]
)
if ret != 0:
    print('Load ONNX failed!')
    exit(ret)
print('Done')

# 构建RKNN模型（量化）
print('--> Building RKNN model')
# 量化需要校准数据集（建议100-1000张图片）
calib_data = np.random.randn(100, 3, 640, 640).astype(np.float32)

ret = rknn.build(
    do_quantization=True,   # 启用INT8量化
    dataset='./calib_data.npy'  # 校准数据集（可选）
)
if ret != 0:
    print('Build RKNN failed!')
    exit(ret)
print('Done')

# 导出RKNN模型
print('--> Export RKNN model')
ret = rknn.export_rknn('./yolov8n_rk3588_int8.rknn')
if ret != 0:
    print('Export RKNN failed!')
    exit(ret)
print('Done')

# 释放资源
rknn.release()
```

### 2.3 Step 3: 验证RKNN模型

#### 推理测试脚本（`verify_rknn_model.py`）
```python
import numpy as np
import cv2
from rknn.api import RKNN

# 初始化RKNN对象
rknn = RKNN(verbose=False)

# 加载RKNN模型
print('--> Loading RKNN model')
ret = rknn.load_rknn('./yolov8n_rk3588_int8.rknn')
if ret != 0:
    print('Load RKNN failed!')
    exit(ret)
print('Done')

# 初始化运行时环境
print('--> Init runtime environment')
ret = rknn.init_runtime(
    target='rk3588',        # 目标平台
    device_id='192.168.1.100'  # RK3588 IP地址（可选）
)
if ret != 0:
    print('Init runtime failed!')
    exit(ret)
print('Done')

# 准备输入数据
img = cv2.imread('./test_images/test.jpg')
img = cv2.resize(img, (640, 640))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = np.expand_dims(img, axis=0)  # 添加batch维度
img = img.astype(np.float32)

# 推理
print('--> Running inference')
outputs = rknn.inference(inputs=[img])
print('Done')

# 后处理（解析YOLOv8输出）
# outputs[0] shape: (1, 84, 8400) for YOLOv8n
print('Output shape:', outputs[0].shape)

# 释放资源
rknn.release()
```

---

## 三、量化原理与技巧

### 3.1 为什么要量化？
- **减少模型大小**：FP32 (4 bytes) → INT8 (1 byte)，缩小4倍
- **加速推理**：INT8计算比FP32快2-4倍
- **降低功耗**：NPU对INT8计算有专门优化

### 3.2 量化方法
| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **Post-Training Quantization (PTQ)** | 简单快速，不需要重训练 | 精度损失较大（3-5%） | 快速部署，原型验证 |
| **Quantization-Aware Training (QAT)** | 精度损失小（1-2%） | 需要重训练，耗时 | 精度要求高的场景 |

### 3.3 减小精度损失的技巧
1. **使用足够的校准数据**：建议100-1000张代表性图片
2. **选择代表性校准数据**：覆盖各种场景（光照、角度、类别）
3. **分层量化**：对敏感层（如检测头）使用FP16，其他层使用INT8
4. **使用KL散度校准**：`quantized_algorithm='kl'`

---

## 四、常见问题排查

### 4.1 ONNX转换失败

#### Q1: `ValueError: Unsupported opset version: 17`
**原因**：RKNN-Toolkit2只支持ONNX opset 12-15

**解决**：
```python
# 导出ONNX时指定opset版本
model.export(format='onnx', opset=12)
```

#### Q2: `RuntimeError: ONNX model has dynamic input/output`
**原因**：RKNN不支持动态输入尺寸

**解决**：
```python
# 导出时禁用动态轴
model.export(format='onnx', dynamic=False, imgsz=(640, 640))
```

### 4.2 RKNN构建失败

#### Q1: `E RKNN: [api] RKNN build failed. Error: -1`
**原因**：ONNX模型包含RKNN不支持的算子

**解决**：
```bash
# 检查ONNX模型支持的算子
python -c "
import onnx
model = onnx.load('yolov8n.onnx')
for node in model.graph.node:
    print(node.op_type)
"

# 简化模型（移除不支持的算子）
python -m onnxsim yolov8n.onnx yolov8n_sim.onnx
```

#### Q2: `W RKNN: Quantization accuracy may drop significantly`
**原因**：校准数据不足或代表性不够

**解决**：
```python
# 准备更多校准数据（建议100-1000张）
import numpy as np

# 从训练集随机选择100张图片
calib_images = []
for i in range(100):
    img = cv2.imread(f'./train_images/{i}.jpg')
    img = cv2.resize(img, (640, 640))
    calib_images.append(img)

# 保存为npy文件
calib_data = np.array(calib_images, dtype=np.float32)
np.save('./calib_data.npy', calib_data)

# 重新构建RKNN模型
rknn.build(do_quantization=True, dataset='./calib_data.npy')
```

---

## 五、性能优化建议

### 5.1 模型层面
- **使用更小的模型**：YOLOv8n (3.2M params) → YOLOv8s (11.2M params)
- **剪枝**：移除不重要的权重（需重训练）
- **蒸馏**：用大模型（Teacher）指导小模型（Student）训练

### 5.2 推理层面
- **批处理**：一次推理多张图片（`batch_size=4`）
- **异步推理**：使用`rknn.inference_async()`
- **多线程**：多个线程同时推理（利用多核NPU）

---

## 六、下一步

模型转换完成后，继续阅读：
- [C++推理部署](./inference_deployment.md)
- [性能优化笔记](./performance_optimization.md)

---

*最后更新: 2026-05-28*
