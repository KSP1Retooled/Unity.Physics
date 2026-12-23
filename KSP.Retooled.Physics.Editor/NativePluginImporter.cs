using UnityEditor;
using UnityEngine;

namespace KSP.Retooled.Physics.Editor
{
    /// <summary>
    /// Configure RetooledPhysics to load at startup on the host platform, before Unity selects its physics
    /// backend.
    /// </summary>
    public static class NativePluginImporter
    {
        private const string Folder = "Assets/Plugins/x86_64/";

        public static void Configure()
        {
            string extension = Application.platform switch
            {
                RuntimePlatform.WindowsEditor => ".dll",
                RuntimePlatform.OSXEditor => ".dylib",
                _ => ".so",
            };

            string path = Folder + "RetooledPhysics" + extension;
            AssetDatabase.ImportAsset(path);
            PluginImporter importer = AssetImporter.GetAtPath(path) as PluginImporter;
            if (importer == null)
            {
                Debug.LogError($"[RetooledPhysics] {path} did not import as a plugin");
                return;
            }

            // The macOS plug-in is a universal binary, which Intel and Apple silicon Macs both load.
            string cpu = Application.platform == RuntimePlatform.OSXEditor ? "AnyCPU" : "x86_64";

            importer.isPreloaded = true;
            importer.SetCompatibleWithAnyPlatform(false);
            importer.SetCompatibleWithEditor(true);
            importer.SetEditorData("CPU", cpu);
            importer.SetEditorData("OS", EditorOperatingSystem());

            BuildTarget player = PlayerTarget();
            foreach (BuildTarget target in new[] { BuildTarget.StandaloneWindows64, BuildTarget.StandaloneOSX, BuildTarget.StandaloneLinux64 })
            {
                importer.SetCompatibleWithPlatform(target, target == player);
                importer.SetPlatformData(target, "CPU", target == player ? cpu : "None");
            }

            importer.SaveAndReimport();
        }

        private static string EditorOperatingSystem()
        {
            return Application.platform switch
            {
                RuntimePlatform.WindowsEditor => "Windows",
                RuntimePlatform.OSXEditor => "OSX",
                _ => "Linux",
            };
        }

        private static BuildTarget PlayerTarget()
        {
            return Application.platform switch
            {
                RuntimePlatform.WindowsEditor => BuildTarget.StandaloneWindows64,
                RuntimePlatform.OSXEditor => BuildTarget.StandaloneOSX,
                _ => BuildTarget.StandaloneLinux64,
            };
        }
    }
}
