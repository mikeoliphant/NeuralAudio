// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

namespace NeuralAudio
{
    /// <summary>
    /// A model, from NeuralModelLoader. Use it from one thread at a time.
    /// </summary>
    public unsafe class NeuralModel : IDisposable
    {
        readonly ModelHandle nativeModel;

        internal NeuralModel(ModelHandle nativeModel)
        {
            this.nativeModel = nativeModel;
        }

        /// <summary>
        /// Whether the model is run by code made for its exact architecture, which is faster
        /// </summary>
        public bool IsStatic { get { return NativeApi.IsStatic(nativeModel); } }

        /// <summary>
        /// The implementation that runs the model, which isn't always the one the loader was asked for
        /// </summary>
        public EModelLoadMode LoadMode { get { return (EModelLoadMode)NativeApi.GetLoadMode(nativeModel); } }

        /// <summary>
        /// The sample rate the model was trained at
        /// </summary>
        public float SampleRate { get { return NativeApi.GetSampleRate(nativeModel); } }

        /// <summary>
        /// The level of the audio input in dBu. It starts as the loader's.
        /// </summary>
        public float AudioInputLevelDBu
        {
            get { return NativeApi.GetModelAudioInputLevelDBu(nativeModel); }
            set { NativeApi.SetModelAudioInputLevelDBu(nativeModel, value); }
        }

        public float RecommendedInputDBAdjustment { get { return NativeApi.GetRecommendedInputDBAdjustment(nativeModel); } }
        public float RecommendedOutputDBAdjustment { get { return NativeApi.GetRecommendedOutputDBAdjustment(nativeModel); } }

        /// <summary>
        /// How many samples of input the output depends on, or -1 if that is unknown or not fixed (as for LSTM models)
        /// </summary>
        public int ReceptiveFieldSize { get { return NativeApi.GetReceptiveFieldSize(nativeModel); } }

        /// <summary>
        /// The version in the model file, or empty if it doesn't have one
        /// </summary>
        public string ModelVersion { get { return NativeApi.GetModelVersion(nativeModel); } }

        /// <summary>
        /// Whether the model can trade quality for speed, with QualityScaleFactor
        /// </summary>
        public bool HasQualityScaling { get { return NativeApi.HasQualityScaling(nativeModel); } }

        /// <summary>
        /// From 0 (fastest) to 1 (best quality). Setting it does nothing if the model doesn't have quality scaling. It is only
        /// real-time safe if IsQualityChangeRealtimeSafe() says so.
        /// </summary>
        public float QualityScaleFactor
        {
            get { return NativeApi.GetQualityScaleFactor(nativeModel); }
            set { NativeApi.Check(NativeApi.SetQualityScaleFactor(nativeModel, value)); }
        }

        public bool IsQualityChangeRealtimeSafe(float newScaleFactor)
        {
            return NativeApi.IsQualityChangeRealtimeSafe(nativeModel, newScaleFactor);
        }

        /// <summary>
        /// A metadata field of the model file, as JSON text (so a string has quotes around it), or empty if the model doesn't
        /// have it. Names are case sensitive.
        /// </summary>
        public string GetMetadata(string fieldName)
        {
            ArgumentNullException.ThrowIfNull(fieldName);

            return NativeApi.GetModelMetadata(nativeModel, fieldName);
        }

        /// <summary>
        /// Sets the most samples that will be processed at once. Not real-time safe.
        /// </summary>
        public void SetMaxAudioBufferSize(int bufferSize)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bufferSize);

            NativeApi.Check(NativeApi.SetMaxAudioBufferSize(nativeModel, bufferSize));
        }

        /// <summary>
        /// Runs silence through the model, so that it is settled when the audio starts. Models are loaded that way unless the
        /// loader was told not to. Not real-time safe.
        /// </summary>
        public void Prewarm()
        {
            NativeApi.Check(NativeApi.PrewarmModel(nativeModel));
        }

        /// <summary>
        /// Processes all of input. output must be at least as long, and can be the same memory. Doesn't allocate.
        /// </summary>
        public void Process(ReadOnlySpan<float> input, Span<float> output)
        {
            if (output.Length < input.Length)
                throw new ArgumentException("The output is shorter than the input", nameof(output));

            fixed (float* inputPtr = input)
            fixed (float* outputPtr = output)
            {
                NativeApi.Process(nativeModel, inputPtr, outputPtr, (nuint)input.Length);
            }
        }

        /// <summary>
        /// Processes the first numSamples of input
        /// </summary>
        public void Process(ReadOnlySpan<float> input, Span<float> output, uint numSamples)
        {
            Process(input.Slice(0, checked((int)numSamples)), output);
        }

        public void Dispose()
        {
            nativeModel.Dispose();

            GC.SuppressFinalize(this);
        }
    }
}
