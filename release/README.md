# MoE-Turbo Windows release launcher

`MoE-Turbo-Setup.exe` is a small bootstrapper. Double-clicking it chooses
`D:\MoE-Turbo` when the D drive exists, downloads the source archive if the
project is not present, runs `MoE-Turbo.cmd setup`, and starts the local
service. Re-running it reuses the existing environment and model files.

The default runtime context is 256K. A full 1M context remains an explicit
operator choice through `MoE-Turbo.cmd fill --context 1048576` or a custom plan.

The launcher source is `MoE-Turbo-Setup.cs`. It is intentionally small and can
be rebuilt with the .NET Framework C# compiler shipped with Windows.
