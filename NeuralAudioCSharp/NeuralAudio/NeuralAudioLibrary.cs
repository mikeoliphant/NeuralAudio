// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace NeuralAudio
{
    /// <summary>
    /// The native library. On x64 there are two builds: NeuralAudioCAPI-avx2 is loaded if the CPU has AVX2 and FMA, and
    /// NeuralAudioCAPI if it doesn't. The choice is made once, at the first call into the library. Their output differs
    /// slightly, from rounding.
    /// </summary>
    public static class NeuralAudioLibrary
    {
        public const string BaselineName = "NeuralAudioCAPI";
        public const string Avx2Name = "NeuralAudioCAPI-avx2";

        /// <summary>
        /// The environment variable that, set to 1, loads the baseline build whatever the CPU has
        /// </summary>
        public const string ForceBaselineVariable = "NEURALAUDIO_FORCE_BASELINE";

        /// <summary>
        /// Load the baseline build whatever the CPU has, for comparisons and debugging. Has no effect once the library is
        /// loaded, so set it before using anything else in NeuralAudio.
        /// </summary>
        public static bool ForceBaseline { get; set; }

        /// <summary>
        /// The build that was loaded (BaselineName or Avx2Name), or null before the first call into the library
        /// </summary>
        public static string? LoadedLibrary { get; private set; }

        /// <summary>
        /// What the loaded build was compiled for: "avx2", "avx", "sse2", "neon" or "scalar"
        /// </summary>
        public static string InstructionSet => NativeApi.GetString(NativeApi.GetNeuralAudioInstructionSet());

        /// <summary>
        /// The native library's version
        /// </summary>
        public static string Version => NativeApi.GetString(NativeApi.GetNeuralAudioVersion());

        // Finds the library for this assembly's imports
        internal static IntPtr Resolve(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
        {
            if (libraryName != BaselineName)
                return IntPtr.Zero;

            bool forceBaseline = ForceBaseline || (Environment.GetEnvironmentVariable(ForceBaselineVariable) == "1");

            if (!forceBaseline && Avx2.IsSupported && Fma.IsSupported &&
                NativeLibrary.TryLoad(Avx2Name, assembly, searchPath, out IntPtr avx2))
            {
                LoadedLibrary = Avx2Name;

                return avx2;
            }

            if (NativeLibrary.TryLoad(BaselineName, assembly, searchPath, out IntPtr baseline))
            {
                LoadedLibrary = BaselineName;

                return baseline;
            }

            // The runtime's own search, and its DllNotFoundException
            return IntPtr.Zero;
        }
    }
}
