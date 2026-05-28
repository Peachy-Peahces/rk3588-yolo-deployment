# 环境搭建详细步骤

> 更新时间：2026-05-28
> 适用平台：Ubuntu 20.04+ / RK3588 Ubuntu 20.04+

---

## 一、主机端环境（模型转换）

### 1.1 系统要求
- **操作系统**：Ubuntu 18.04 / 20.04 / 22.04
- **Python版本**：Python 3.6 / 3.8 / 3.10
- **内存**：建议 8GB 以上
- **磁盘空间**：至少 10GB 可用空间

### 1.2 安装依赖

#### Step 1: 创建虚拟环境（推荐）
```bash
# 创建Python虚拟环境
python3 -m venv rknn_env
source rknn_env/bin/activate

# 或使用conda
conda create -n rknn_env python=3.8
conda activate rknn_env
```

#### Step 2: 安装RKNN-Toolkit2
```bash
# 安装RKNN-Toolkit2 (1.6.0版本，支持RK3588)
pip install rknn-toolkit2==1.6.0

# 验证安装
python -c "from rknn.api import RKNN; print('RKNN-Toolkit2 installed successfully')"
```

#### Step 3: 安装PyTorch和YOLOv8
```bash
# 安装PyTorch (CPU版本即可)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 安装Ultralytics (YOLOv8)
pip install ultralytics

# 验证YOLOv8
yolo predict model=yolov8n.pt source='https://ultralytics.com/images/bus.jpg'
```

#### Step 4: 安装ONNX相关工具
```bash
# 安装ONNX和简化工具
pip install onnx onnx-simplifier onnxruntime

# 验证ONNX
python -c "import onnx; print('ONNX version:', onnx.__version__)"
```

### 1.3 下载YOLOv8预训练模型
```bash
# 下载YOLOv8n预训练模型
yolo download model=yolov8n.pt

# 或手动下载
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
```

---

## 二、板端环境（RK3588推理）

### 2.1 系统要求
- **操作系统**：RK3588 Ubuntu 20.04 / Debian 10+
- **NPU驱动**：已集成在官方系统中
- **存储空间**：至少 2GB 可用空间

### 2.2 刷官方Ubuntu系统

#### Step 1: 下载官方Ubuntu镜像
```bash
# 从瑞芯微官网下载
# 地址：http://www.rock-chips.com/a/cn/download/linux/
# 选择：RK3588 Ubuntu 20.04 Desktop/Server
```

#### Step 2: 烧写系统到SD卡或eMMC
```bash
# 使用balenaEtcher或RKDevTool烧写镜像
# 参考官方教程：https://wiki.radxa.com/Rock4/install
```

#### Step 3: 启动RK3588并配置网络
```bash
# 登录系统（默认用户名密码：rock/rock）
# 配置网络
sudo nmcli device wifi connect <SSID> password <PASSWORD>

# 或使用网线
sudo dhclient eth0
```

### 2.3 安装RKNN Runtime（推理库）

#### 方法1：使用apt安装（推荐）
```bash
# 添加瑞芯微官方源
sudo apt update
sudo apt install -y librknnrt-dev librknnrt1

# 验证安装
ls /usr/lib/librknnrt.so
```

#### 方法2：手动安装
```bash
# 从RKNN-Toolkit2包中复制librknnrt.so
# 主机端执行：
scp ~/.local/lib/python3.8/site-packages/rknn/api/libs/librknnrt.so rock@192.168.1.100:~/

# 板端执行：
sudo cp ~/librknnrt.so /usr/lib/
sudo ldconfig
```

### 2.4 安装OpenCV
```bash
# 安装OpenCV开发库
sudo apt update
sudo apt install -y libopencv-dev python3-opencv

# 验证OpenCV
python3 -c "import cv2; print('OpenCV version:', cv2.__version__)"
```

### 2.5 安装C++编译环境
```bash
# 安装build-essential和CMake
sudo apt update
sudo apt install -y build-essential cmake git

# 验证安装
gcc --version
cmake --version
```

---

## 三、测试环境

### 3.1 主机端测试（模型转换）
```bash
cd /path/to/rk3588-yolov8-deployment/convert

# 测试RKNN-Toolkit2
python test_rknn_installation.py

# 预期输出：
# RKNN version: 1.6.0
# TensorFlow version: 2.x.x
# ONNX version: 1.13.0
# ✅ All dependencies installed successfully!
```

### 3.2 板端测试（推理部署）
```bash
# SSH登录到RK3588
ssh rock@192.168.1.100

# 测试NPU可用性
cat /sys/kernel/debug/rknpu/version

# 预期输出：
# RKNPU driver version: x.x.x

# 测试OpenCV
python3 -c "import cv2; print(cv2.getBuildInformation())"

# 测试C++编译环境
echo '#include <iostream>' > test.cpp
echo 'int main() { std::cout << "Hello RK3588!" << std::endl; }' >> test.cpp
g++ test.cpp -o test && ./test

# 预期输出：
# Hello RK3588!
```

---

## 四、常见问题排查

### 4.1 主机端问题

#### Q1: RKNN-Toolkit2安装失败（Python版本不匹配）
**错误**：`ERROR: rknn-toolkit2 requires Python 3.6/3.8/3.10, but you have Python 3.11`

**解决**：
```bash
# 创建Python 3.8虚拟环境
conda create -n rknn_env python=3.8
conda activate rknn_env
pip install rknn-toolkit2==1.6.0
```

#### Q2: ONNX模型转换失败（opset版本过高）
**错误**：`ValueError: Unsupported opset version: 17`

**解决**：
```python
# 导出ONNX时指定opset版本
model.export(format='onnx', opset=12)  # 使用opset 12
```

### 4.2 板端问题

#### Q1: NPU无法识别（驱动未加载）
**错误**：`Error: Failed to open NPU device`

**解决**：
```bash
# 检查NPU驱动状态
lsmod | grep rknpu

# 如果未加载，手动加载
sudo modprobe rknpu

# 设置开机自动加载
echo 'rknpu' | sudo tee -a /etc/modules
```

#### Q2: librknnrt.so无法找到
**错误**：`error while loading shared libraries: librknnrt.so: cannot open shared object file`

**解决**：
```bash
# 检查库文件是否存在
ls /usr/lib/librknnrt.so

# 如果不存在，重新安装
sudo apt install --reinstall librknnrt-dev

# 更新动态链接库缓存
sudo ldconfig

# 验证
ldconfig -p | grep rknn
```

---

## 五、下一步

环境搭建完成后，继续阅读：
- [模型转换教程](./model_conversion.md)
- [C++推理部署](./inference_deployment.md)
- [性能优化笔记](./performance_optimization.md)

---

*最后更新: 2026-05-28*
