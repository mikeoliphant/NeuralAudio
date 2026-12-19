// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

using Microsoft.VisualBasic;
using System;
using System.Runtime.InteropServices;

namespace NeuralAudio
{
    static class NativeApi
    {
        public const string NEURAL_AUDIO_LIB_NAME = "NeuralAudioCAPI";

        // Returns a pointer to a static string: IntPtr, so that the marshaller doesn't try to free it
        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern IntPtr GetNeuralAudioVersion();

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern IntPtr CreateLoader();

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern void DeleteLoader(IntPtr loader);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern IntPtr CreateModelFromFile(IntPtr loader, [MarshalAs(UnmanagedType.LPWStr)]string modelPath);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern void DeleteModel(IntPtr model);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern void SetLSTMLoadMode(IntPtr loader, int loadMode);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern void SetWaveNetLoadMode(IntPtr loader, int loadMode);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern void SetAudioInputLevelDBu(IntPtr loader, float audioDBu);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern void SetDefaultMaxAudioBufferSize(IntPtr loader, int maxSize);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern int GetLoadMode(IntPtr model);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern bool IsStatic(IntPtr model);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern void SetMaxAudioBufferSize(IntPtr model, int maxSize);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern float GetRecommendedInputDBAdjustment(IntPtr model);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern float GetRecommendedOutputDBAdjustment(IntPtr model);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern float GetSampleRate(IntPtr model);

        [DllImport(NEURAL_AUDIO_LIB_NAME)]
        public static extern unsafe void Process(IntPtr model, float* input, float* output, uint numSamples);
    }
}
