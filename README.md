# Game OCR Demo

一个基于 Windows 的游戏 OCR 演示项目：

- 选择目标游戏窗口
- 实时截图并执行 OCR
- 根据关键词触发动作（示例：抓鬼坐标定位）
- 在浏览器中实时预览标注结果

当前代码针对梦幻西游场景做了示例规则，但整体结构可复用到其他游戏/应用。

该项目会定时获取梦幻西游窗口接口，然后进行 OCR，识别出鬼的坐标，然后渲染出来鬼的坐标范围。

用于辅助无眼抓鬼。

<div style="width: 320px; display: flex; align-content: center;">
  <img src="./screenshot/1.png" alt="截图1" />
  <img src="./screenshot/2.png" alt="截图2" />
</div>

## 功能概览

- 窗口选择：通过控制台列出所有可见窗口并选择目标窗口
- 屏幕采集：自动在窗口截图与客户区截图中选择信息量更高的一张，降低黑屏概率
- OCR 识别：
  - 优先使用 RapidOCR（ONNXRuntime）
  - 失败时回退到手写检测+识别兜底流程
- 规则触发：命中关键词后执行动作（当前示例为 `start_ghost_hunt`）
- 可视化预览：内置 HTTP 预览页，自动刷新最新标注图

## 环境要求

- 操作系统：Windows（依赖 `pywin32`）
- Python：建议 3.10+
- 显卡加速（可选）：支持 DirectML 的 Windows 环境

## 安装

1. 创建并激活虚拟环境（可选但推荐）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. 安装依赖

```powershell
pip install -r requirements.txt
```

3. 准备模型文件

项目默认读取以下文件（目录已在仓库中预留）：

- `models/det.onnx`
- `models/rec.onnx`
- `models/dict.txt`

如需重新下载，可参考：

- https://huggingface.co/webnn/PP-OCRv5-ONNX

## 快速开始

运行主程序：

```powershell
python main.py
```

启动后流程：

1. 控制台打印窗口列表
2. 输入窗口编号后开始循环采集+OCR
3. 自动启动预览服务（默认 `http://127.0.0.1:8000`）
4. 命中关键词规则时执行示例动作并刷新预览图

停止程序：`Ctrl + C`

## 预览页面

- 地址：`http://127.0.0.1:8000`
- 刷新策略：前端轮询 `state`，版本变化后拉取 `image`
- 默认行为：
  - 有新图时显示最新内存帧
  - 未产生帧时显示占位图

独立运行预览服务（仅用于调试）：

```powershell
python preview_server.py
```

## 关键配置

### 1) 关键词规则

在 `main.py` 中修改 `KEYWORD_RULES`：

```python
KEYWORD_RULES = [
		{
				"name": "抓鬼任务",
				"keywords": ["抓鬼"],
				"action": "start_ghost_hunt",
				"cooldown": 1.0,
		}
]
```

字段说明：

- `keywords`：命中任一关键词即触发
- `action`：动作函数路由名
- `cooldown`：同一动作最小触发间隔（秒）

### 2) OCR 识别区域

当前主流程示例在 `main.py` 中使用：

```python
top_right_region = (120, 320, 330, 450)
result = run_ocr(img, regions=[top_right_region])
```

默认按像素坐标 `(x1, y1, x2, y2)` 解释。也支持比例坐标（`normalized=True`，范围 0~1）。

### 3) 抓鬼结果落盘开关

`ghost_hunt` 默认仅更新内存预览帧，不强制写磁盘。

若希望每次都写入 `debug_frames/ghost_hunt.jpg`，设置环境变量：

```powershell
$env:SAVE_GHOST_HUNT_TO_DISK = "1"
python main.py
```

## 目录结构

```text
.
├─ main.py                 # 主循环：选窗体、截图、OCR、规则触发
├─ capture.py              # 窗口截图与黑帧检测
├─ window_selector.py      # 窗口枚举与选择
├─ ocr_engine.py           # OCR 引擎与预处理/识别流程
├─ preview_server.py       # 预览 HTTP 服务
├─ models/                 # ONNX 模型与字典
├─ resource/map/           # 地图资源
├─ debug_frames/           # 输出调试图（可选）
├─ debug_crops/            # OCR 裁剪调试图
└─ debug_preprocess/       # 预处理调试图
```

## 常见问题

### 1) 捕获到黑帧

如果控制台出现黑帧提示，请检查：

- 游戏窗口未被遮挡
- 脚本与游戏权限一致（都管理员或都非管理员）
- 游戏不是独占全屏（建议无边框窗口/窗口化）

### 2) 没有使用 GPU（DirectML）

程序会打印 ONNXRuntime Provider 信息。若没有 `DmlExecutionProvider`，会自动回退 CPU。

可检查：

- `onnxruntime-directml` 是否安装成功
- 是否同时安装了冲突版本的 `onnxruntime`

### 3) OCR 误识别较多

可从以下方向调整：

- 缩小识别区域到文字密集区
- 调整 `main.py` 轮询间隔与规则冷却时间
- 在 `ocr_engine.py` 中启用/调整预处理步骤（灰度、二值化、增强等）
