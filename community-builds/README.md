# 社区编译产物与支持列表 / Community Builds

本目录用于收录社区成员从源码编译并测试通过的 Qwen4-8G-Turbo 引擎构建、构建配方和验证记录。主仓库不提供官方预编译引擎或模型权重，也不接受把大体积二进制、权重或凭据直接提交进 Git。

## 提交内容

每次提交对应一个独立的 JSON 清单，文件名与清单中的 `id` 一致，例如：

```text
community-builds/linux-x64-sm89-ubuntu2404.json
community-builds/windows-x64-sm89-msvc1444.json
```

也可以在同一 PR 中提交小型文本构建配方或补丁说明，例如 `community-builds/<id>/build-notes.md`。编译好的引擎和视觉编码器请发布到你自己的 GitHub Release、Hugging Face 仓库或其他可公开访问的 HTTPS 地址，并在清单的 `artifacts` 中提供下载地址、大小和 SHA-256。

禁止提交：

- 模型权重（`.gguf`、`.safetensors` 等）
- 编译产物二进制（`.exe`、`.dll`、`.so`、`.bin`、压缩包等）
- API Key、Token、密码、私钥或任何个人凭据

## 提交流程

1. Fork 本仓库并创建分支。
2. 复制 `TEMPLATE.json` 为 `community-builds/<id>.json`，填写真实构建信息。
3. 确认清单中至少包含：
   - 平台（`linux` / `windows`）、架构、GPU 架构（当前参考目标为 `sm_89`）
   - 对应的本仓库提交、PolyStrata 上游提交、补丁 SHA-256
   - 编译器、CUDA、CMake 版本与关键构建选项
   - 引擎和视觉编码器产物的 SHA-256、大小和公开下载地址
   - 你实际执行过的验证项与结果
   - 许可证声明（仓库代码 Apache-2.0、PolyStrata MIT、权重遵循各自上游许可）
4. 运行 `python3 tools/lint_repo.py` 与单元测试，确认清单格式和禁止文件检查通过。
5. 提交 PR，在 PR 描述中说明构建环境、修改内容、测试日志或结果摘要。维护者审核后会合并到支持列表；通过审核的构建可以被其他用户参考或使用。

## 审核标准

- 构建来源和补丁可追溯，二进制 SHA-256 与实际发布产物一致。
- 已通过 `python local.py check --full`，并至少完成一次参考服务的最小推理验证（建议同时运行 `deploy/Verify-Production.py`）。
- 不含权重、大体积二进制或凭据；外部下载地址可访问且不会要求提交者私密凭据。
- 如修改了原生引擎补丁，需明确说明修改点与兼容性影响。

模板字段说明见 [`TEMPLATE.json`](TEMPLATE.json)；英文说明见文末。

---

# English

This directory collects community-built and community-verified engine builds, build recipes and verification records for Qwen4-8G-Turbo. The main repository ships source code and patches, not prebuilt engines or model weights.

To add a build to the supported-builds list:

1. Fork the repository and create a branch.
2. Copy `TEMPLATE.json` to `community-builds/<id>.json` (the file name must match `id`).
3. Fill in real platform, GPU, source commit, patch SHA-256, toolchain, artifact SHA-256/size and a public HTTPS artifact URL. Small text build notes may be added under `community-builds/<id>/`.
4. Do **not** commit model weights, compiled binaries, archives, API keys or other credentials.
5. Run `python3 tools/lint_repo.py` and the unit tests, then open a pull request describing your build and verification results.

A submission should include a passing `python local.py check --full` and a minimal inference smoke test (running `deploy/Verify-Production.py` is recommended). Host large artifacts on your own GitHub Release, Hugging Face repository or another public HTTPS location. Repository code is Apache-2.0; PolyStrata is MIT; model weights remain under their upstream licenses.
