# Windows 图片与视频处理

`MoE-Turbo.cmd setup` 会检查本地视觉程序能否处理 Qwen4 的双帧时序输入。安装、环境检查和实际推理都使用 [同一选择逻辑](../windows/setup/vision/selection.py)。

- 本地编译的 PolyStrata 优先使用与推理程序同目录、带时序视频支持的 `strata-vision.exe`。
- 预编译引擎若缺少视频支持，或所选后端为 llama.cpp，则使用 `build\vision-cpu\bin\strata-vision.exe`。这条路径的图像处理无需 CUDA。文本模型仍由已选的 CPU、Vulkan 或 CUDA 后端执行。
- 加载模型时检查程序、权重和投影器。首次收到媒体时启动视觉进程，后续请求共享投影缓存。每次请求的合并文件在结束时释放。

## 安装与诊断

在 Windows x64 的项目根目录执行。编译器临时文件、构建输出和下载缓存均放在该目录内。

```powershell
.\MoE-Turbo.cmd setup
.\MoE-Turbo.cmd doctor
.venv\Scripts\python -m windows.setup.vision --check --json
```

最后一个命令专门检查独立 CPU 视觉程序。只安装过带视频支持的原生引擎时，可以按需执行以下命令生成独立版本。

```powershell
.venv\Scripts\python -m windows.setup.vision --build
```

构建优先复用现有 MSVC，启用静态运行库。缺少 MSVC 或编译失败时可以下载[锁定的 llvm-mingw 工具链](../windows/setup/vision/toolchain.json)。使用 `--no-download` 可关闭工具链下载。构建日志保存在 `.work\logs\vision-cpu-build.log`。

安装器会检查 PE 架构、导入库和时序处理标记。已存在的异常文件会触发明确报错。运行时使用 [Reader](../inference/vision/reader.py) 处理媒体。上游视觉程序对带空格的工作目录有限制，建议使用 `D:\MoE-Turbo`。

## 两个程序的逐字节对照

在同时装有两个程序和相同权重的机器上执行。

```powershell
.venv\Scripts\python -m verification.provider.vision_parity
```

[Windows 11 实机记录](../verification/evidence/rtx4070-laptop/vision-readers.json)中，红图和重复红图各产生 49 个视觉词元。红转蓝和蓝转红两段视频各产生两组 64 个视觉词元。相同素材在两个程序下的投影文件摘要一致，反转时间顺序会改变投影。这个检查覆盖视觉预处理和投影，最终回答另用官方 SDK 测试。独立程序已通过现有 MSVC 编译验证，便携工具链在无 CUDA 笔记本上的全流程仍需实测。
