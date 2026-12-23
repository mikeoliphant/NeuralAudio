// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;
using System.Text;

namespace NeuralAudio
{
    // The C API (NeuralAudioCAPI/NeuralAudioCApi.h)
    static unsafe partial class NativeApi
    {
        const string Library = NeuralAudioLibrary.BaselineName;

        // Runs before the first call into the library: from then on the resolver picks the build
        static NativeApi()
        {
            NativeLibrary.SetDllImportResolver(typeof(NativeApi).Assembly, NeuralAudioLibrary.Resolve);
        }

        internal static string GetString(IntPtr text)
        {
            return Marshal.PtrToStringUTF8(text) ?? "";
        }

        internal static string GetLastError()
        {
            return GetString(GetNeuralAudioLastError());
        }

        internal static void Check(bool succeeded)
        {
            if (!succeeded)
                throw new InvalidOperationException(GetLastError());
        }

        internal static string GetModelVersion(ModelHandle model)
        {
            byte[] buffer = new byte[(int)GetModelVersion(model, null, 0) + 1];

            fixed (byte* bufferPtr = buffer)
            {
                GetModelVersion(model, bufferPtr, (nuint)buffer.Length);
            }

            return Encoding.UTF8.GetString(buffer, 0, buffer.Length - 1);
        }

        internal static string GetModelMetadata(ModelHandle model, string fieldName)
        {
            byte[] buffer = new byte[(int)GetModelMetadata(model, fieldName, null, 0) + 1];

            fixed (byte* bufferPtr = buffer)
            {
                GetModelMetadata(model, fieldName, bufferPtr, (nuint)buffer.Length);
            }

            return Encoding.UTF8.GetString(buffer, 0, buffer.Length - 1);
        }

        // Library. The strings belong to the library: IntPtr, so that the marshaller doesn't try to free them.

        [LibraryImport(Library)]
        internal static partial IntPtr GetNeuralAudioVersion();

        [LibraryImport(Library)]
        internal static partial IntPtr GetNeuralAudioInstructionSet();

        [LibraryImport(Library)]
        internal static partial IntPtr GetNeuralAudioLastError();

        // Loader

        [LibraryImport(Library)]
        internal static partial LoaderHandle CreateLoader();

        [LibraryImport(Library)]
        internal static partial void DeleteLoader(IntPtr loader);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SetLSTMLoadMode(LoaderHandle loader, int loadMode);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SetWaveNetLoadMode(LoaderHandle loader, int loadMode);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SupportsLSTMLoadMode(LoaderHandle loader, int loadMode);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SupportsWaveNetLoadMode(LoaderHandle loader, int loadMode);

        [LibraryImport(Library)]
        internal static partial int GetCompositeModelLoadMode(LoaderHandle loader);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SetCompositeModelLoadMode(LoaderHandle loader, int loadMode);

        [LibraryImport(Library)]
        internal static partial float GetAudioInputLevelDBu(LoaderHandle loader);

        [LibraryImport(Library)]
        internal static partial void SetAudioInputLevelDBu(LoaderHandle loader, float audioDBu);

        [LibraryImport(Library)]
        internal static partial int GetDefaultMaxAudioBufferSize(LoaderHandle loader);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SetDefaultMaxAudioBufferSize(LoaderHandle loader, int maxSize);

        [LibraryImport(Library)]
        internal static partial float GetDefaultQualityScaleFactor(LoaderHandle loader);

        [LibraryImport(Library)]
        internal static partial void SetDefaultQualityScaleFactor(LoaderHandle loader, float scaleFactor);

        [LibraryImport(Library)]
        internal static partial int GetExternalSampleRate(LoaderHandle loader);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SetExternalSampleRate(LoaderHandle loader, int sampleRate);

        // Models

        [LibraryImport(Library, StringMarshalling = StringMarshalling.Utf8)]
        internal static partial ModelHandle CreateModelFromFileUtf8(LoaderHandle loader, string modelPath,
            [MarshalAs(UnmanagedType.U1)] bool doPrewarm);

        [LibraryImport(Library, StringMarshalling = StringMarshalling.Utf8)]
        internal static partial ModelHandle CreateModelFromMemory(LoaderHandle loader, byte* data, nuint dataSize, string extension,
            [MarshalAs(UnmanagedType.U1)] bool doPrewarm);

        [LibraryImport(Library)]
        internal static partial void DeleteModel(IntPtr model);

        [LibraryImport(Library)]
        internal static partial int GetLoadMode(ModelHandle model);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool IsStatic(ModelHandle model);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SetMaxAudioBufferSize(ModelHandle model, int maxSize);

        [LibraryImport(Library)]
        internal static partial float GetModelAudioInputLevelDBu(ModelHandle model);

        [LibraryImport(Library)]
        internal static partial void SetModelAudioInputLevelDBu(ModelHandle model, float audioDBu);

        [LibraryImport(Library)]
        internal static partial float GetRecommendedInputDBAdjustment(ModelHandle model);

        [LibraryImport(Library)]
        internal static partial float GetRecommendedOutputDBAdjustment(ModelHandle model);

        [LibraryImport(Library)]
        internal static partial float GetSampleRate(ModelHandle model);

        [LibraryImport(Library)]
        internal static partial int GetReceptiveFieldSize(ModelHandle model);

        [LibraryImport(Library)]
        private static partial nuint GetModelVersion(ModelHandle model, byte* buffer, nuint bufferSize);

        [LibraryImport(Library, StringMarshalling = StringMarshalling.Utf8)]
        private static partial nuint GetModelMetadata(ModelHandle model, string fieldName, byte* buffer, nuint bufferSize);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool HasQualityScaling(ModelHandle model);

        [LibraryImport(Library)]
        internal static partial float GetQualityScaleFactor(ModelHandle model);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool IsQualityChangeRealtimeSafe(ModelHandle model, float scaleFactor);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool SetQualityScaleFactor(ModelHandle model, float scaleFactor);

        [LibraryImport(Library)]
        [return: MarshalAs(UnmanagedType.U1)]
        internal static partial bool PrewarmModel(ModelHandle model);

        [LibraryImport(Library)]
        internal static partial void Process(ModelHandle model, float* input, float* output, nuint numSamples);
    }

    // The native objects, deleted when they are disposed (or finalized, if they never were)

    class LoaderHandle : SafeHandle
    {
        public LoaderHandle()
            : base(IntPtr.Zero, true)
        {
        }

        public override bool IsInvalid => handle == IntPtr.Zero;

        protected override bool ReleaseHandle()
        {
            NativeApi.DeleteLoader(handle);

            return true;
        }
    }

    class ModelHandle : SafeHandle
    {
        public ModelHandle()
            : base(IntPtr.Zero, true)
        {
        }

        public override bool IsInvalid => handle == IntPtr.Zero;

        protected override bool ReleaseHandle()
        {
            NativeApi.DeleteModel(handle);

            return true;
        }
    }
}
