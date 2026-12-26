// MoE-Turbo one-click Windows bootstrapper.
// Build on Windows with:
//   C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /target:exe /r:System.dll /out:MoE-Turbo-Setup.exe MoE-Turbo-Setup.cs
//
// The small launcher downloads the source archive on a clean machine, then
// delegates dependency, engine, and model setup to the repository entry point.
using System;
using System.Diagnostics;
using System.IO;
using System.Net;

internal static class MoeTurboSetup
{
    private const string SourceUrl = "https://github.com/appergb/MoE-Turbo/archive/refs/heads/main.zip";
    private const string MirrorUrl = "https://gh-proxy.com/https://github.com/appergb/MoE-Turbo/archive/refs/heads/main.zip";

    private static string InstallDir
    {
        get
        {
            string drive = Path.GetPathRoot(Environment.CurrentDirectory) ?? "";
            if (Directory.Exists("D:\\") || drive.Equals("D:\\", StringComparison.OrdinalIgnoreCase))
                return "D:\\MoE-Turbo";
            return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "MoE-Turbo");
        }
    }

    private static string PsQuote(string value)
    {
        return "'" + value.Replace("'", "''") + "'";
    }

    private static void DownloadArchive(string destination)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(destination));
        Exception first = null;
        foreach (string url in new[] { SourceUrl, MirrorUrl })
        {
            try
            {
                Console.WriteLine("[download] " + url);
                using (WebClient client = new WebClient())
                    client.DownloadFile(url, destination);
                if (new FileInfo(destination).Length > 0)
                    return;
            }
            catch (Exception ex)
            {
                first = ex;
                Console.WriteLine("[retry] " + ex.Message);
            }
        }
        throw new Exception("Could not download the MoE-Turbo source archive.", first);
    }

    private static void ExtractArchive(string archive, string destination)
    {
        string command = "Expand-Archive -LiteralPath " + PsQuote(archive) +
            " -DestinationPath " + PsQuote(destination) + " -Force";
        ProcessStartInfo psi = new ProcessStartInfo
        {
            FileName = "powershell.exe",
            Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -Command \"" + command + "\"",
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = destination
        };
        using (Process process = Process.Start(psi))
        {
            if (process == null) throw new Exception("Could not start PowerShell to extract the archive.");
            process.WaitForExit();
            if (process.ExitCode != 0) throw new Exception("PowerShell archive extraction failed.");
        }
    }

    private static void CopyTree(string source, string destination)
    {
        Directory.CreateDirectory(destination);
        foreach (string file in Directory.GetFiles(source))
        {
            string target = Path.Combine(destination, Path.GetFileName(file));
            File.Copy(file, target, true);
        }
        foreach (string directory in Directory.GetDirectories(source))
            CopyTree(directory, Path.Combine(destination, Path.GetFileName(directory)));
    }

    private static void EnsureSource()
    {
        string commandFile = Path.Combine(InstallDir, "MoE-Turbo.cmd");
        if (File.Exists(commandFile)) return;

        string bootstrap = Path.Combine(InstallDir, ".work", "bootstrap");
        string archive = Path.Combine(bootstrap, "moe-turbo-main.zip");
        string extracted = Path.Combine(bootstrap, "source");
        Directory.CreateDirectory(bootstrap);
        if (!File.Exists(archive) || new FileInfo(archive).Length == 0)
            DownloadArchive(archive);
        if (Directory.Exists(extracted)) Directory.Delete(extracted, true);
        ExtractArchive(archive, extracted);
        string[] roots = Directory.GetDirectories(extracted);
        if (roots.Length != 1) throw new Exception("Unexpected source archive layout.");
        CopyTree(roots[0], InstallDir);
    }

    private static int RunCommand(string command)
    {
        string entry = Path.Combine(InstallDir, "MoE-Turbo.cmd");
        ProcessStartInfo psi = new ProcessStartInfo
        {
            FileName = Environment.GetEnvironmentVariable("ComSpec") ?? "cmd.exe",
            Arguments = "/d /c call \"" + entry + "\" " + command,
            UseShellExecute = false,
            WorkingDirectory = InstallDir
        };
        using (Process process = Process.Start(psi))
        {
            if (process == null) return 3;
            process.WaitForExit();
            return process.ExitCode;
        }
    }

    private static void Run(string[] args)
    {
        Console.WriteLine("MoE-Turbo Windows one-click setup");
        Console.WriteLine("Install directory: " + InstallDir);
        EnsureSource();
        Console.WriteLine("Preparing Python, engine, model assets, and the local service...");
        bool noDownload = Array.IndexOf(args, "--no-download") >= 0;
        bool noStart = Array.IndexOf(args, "--no-start") >= 0;
        string setupCommand = noDownload ? "setup --no-download" : "setup";
        int setup = RunCommand(setupCommand);
        if (setup != 0) throw new Exception("setup failed with exit code " + setup);
        if (noStart)
        {
            Console.WriteLine("Setup completed. --no-start was requested.");
            return;
        }
        int start = RunCommand("start");
        if (start != 0) throw new Exception("start failed with exit code " + start);
        Console.WriteLine("Ready. Use the desktop shortcuts or MoE-Turbo.cmd stop to stop the service.");
    }

    private static void Main()
    {
        try
        {
            Console.OutputEncoding = System.Text.Encoding.UTF8;
            Run(Environment.GetCommandLineArgs());
        }
        catch (Exception ex)
        {
            Console.WriteLine("ERROR: " + ex.Message);
            Environment.ExitCode = 1;
        }
        Console.WriteLine("Press any key to close...");
        try { Console.ReadKey(true); } catch { }
    }
}
