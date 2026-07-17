# 光镜照片孔隙率分析系统

基于光学显微镜照片自动计算材料样品孔隙率的完整工具。

## 功能特性

- **图像预处理**: 灰度转换、降噪（高斯/中值/双边/NLM）、对比度增强（CLAHE/直方图均衡/拉伸/Gamma）
- **多种阈值分割**: 大津法(OTSU)、Yen、Triangle、Li、自适应高斯/均值、Sauvola、手动阈值
- **后处理**: 形态学开/闭运算、填充空洞、面积过滤、边缘排除
- **全面分析**:
  - 总孔隙率 (%)
  - 孔隙面积 (物理单位)
  - 孔隙数量统计
  - 等效直径分布 (均值/中位数/标准差/最小/最大)
  - 圆度与坚固度分析
  - 局部分区孔隙率 (网格分析)
  - 孔径分布直方图
- **批量处理**: 支持多线程并行处理整个文件夹
- **报告导出**: Excel (.xlsx)、JSON、可视化图表 (PNG)、纯文本
- **图形界面**: 基于 Tkinter 的交互式 GUI

## 安装

```bash
cd PorosityAnalyzer
pip install -r requirements.txt
```

## 使用方法

### 1. 图形界面 (推荐)

```bash
python main.py
```

操作步骤:
1. 点击"打开单张图像"加载光镜照片
2. 调整右侧参数（或使用默认值）
3. 点击"执行分析"
4. 查看结果和叠加图
5. 点击"导出报告"保存 Excel/JSON

### 2. 命令行 - 单张图像

```bash
python main.py --image sample.png --save-mask
```

可选参数:
- `--scale 2.5` : 设置像素比例 (µm/pixel)
- `--threshold otsu` : 阈值方法
- `--remove-small 100` : 过滤小噪点
- `--save-mask` : 保存掩膜和叠加图
- `--show-charts` : 弹出图表窗口

### 3. 命令行 - 批量处理

```bash
python main.py --batch ./photos/ --workers 8
```

### 4. 生成测试图像

如果没有实际光镜照片,可以生成模拟图像进行测试:

```bash
python main.py --demo
python main.py --image demo_images/sample_001.png --save-mask --show-charts
```

## 阈值方法选择指南

| 方法 | 适用场景 |
|------|----------|
| **OTSU** (默认) | 孔隙与基质对比度明显，双峰直方图 |
| **Adaptive Gaussian** | 光照不均匀的图像 |
| **Sauvola** | 纹理复杂的材料 |
| **Manual** | 需要精确控制阈值时 |
| **Yen / Li** | OTSU 效果不佳时的替代方案 |

## 关键概念

- **孔隙率** = 孔隙面积 / 总面积 × 100%
- **等效直径** = 与孔隙面积相等的圆的直径
- **圆度** = 4π × 面积 / 周长² (1 = 正圆, 越接近0越不规则)
- **坚固度** = 孔隙面积 / 凸包面积 (1 = 完全实心)

## 项目结构

```
PorosityAnalyzer/
├── main.py                  # 入口 (GUI / CLI / Demo)
├── gui_app.py               # Tkinter 图形界面
├── image_processor.py       # 图像处理流水线
├── porosity_calculator.py   # 孔隙率计算和统计
├── batch_processor.py       # 批量并行处理
├── report_generator.py      # Excel/JSON/图表报告
├── requirements.txt         # Python 依赖
└── README.md                # 本文件
```

## 依赖

- Python 3.8+
- OpenCV (opencv-python)
- NumPy
- scikit-image
- Matplotlib
- Pillow
- openpyxl
- SciPy
