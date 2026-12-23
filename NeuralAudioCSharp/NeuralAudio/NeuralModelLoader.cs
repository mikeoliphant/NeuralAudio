// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

namespace NeuralAudio
{
    /// <summary>
    /// How a model is run
    /// </summary>
    public enum EModelLoadMode
    {
        Internal,
        RTNeural,
        NAMCore
    }

    /// <summary>
    /// When the sub-models of a composite model (such as a packed NAM A2 model) are initialized
    /// </summary>
    public enum ECompositeModelLoadMode
    {
        /// <summary>
        /// All of them when the model is loaded, so that changing the quality scale factor is always real-time safe
        /// </summary>
        LoadAll,

        /// <summary>
        /// Each one when it is first used
        /// </summary>
        OnDemand
    }

    /// <summary>
    /// Loads models. The settings only affect models loaded after they are set. Models don't need their loader once they are
    /// loaded.
    /// </summary>
    public unsafe class NeuralModelLoader : IDisposable
    {
        readonly LoaderHandle nativeLoader;

        public NeuralModelLoader()
        {
            nativeLoader = NativeApi.CreateLoader();

            NativeApi.Check(!nativeLoader.IsInvalid);
        }

        /// <summary>
        /// LoadAll by default
        /// </summary>
        public ECompositeModelLoadMode CompositeModelLoadMode
        {
            get { return (ECompositeModelLoadMode)NativeApi.GetCompositeModelLoadMode(nativeLoader); }
            set { NativeApi.Check(NativeApi.SetCompositeModelLoadMode(nativeLoader, (int)value)); }
        }

        /// <summary>
        /// The level of the audio input (such as an audio interface) in dBu, for RecommendedInputDBAdjustment. 12 by default.
        /// </summary>
        public float AudioInputLevelDBu
        {
            get { return NativeApi.GetAudioInputLevelDBu(nativeLoader); }
            set { NativeApi.SetAudioInputLevelDBu(nativeLoader, value); }
        }

        /// <summary>
        /// The most samples models will be given to process at once. 128 by default.
        /// </summary>
        public int DefaultMaxAudioBufferSize
        {
            get { return NativeApi.GetDefaultMaxAudioBufferSize(nativeLoader); }
            set
            {
                ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);

                NativeApi.Check(NativeApi.SetDefaultMaxAudioBufferSize(nativeLoader, value));
            }
        }

        /// <summary>
        /// The quality scale factor models start with, for those that support it: from 0 (fastest) to 1 (best quality, the default)
        /// </summary>
        public float DefaultQualityScaleFactor
        {
            get { return NativeApi.GetDefaultQualityScaleFactor(nativeLoader); }
            set { NativeApi.SetDefaultQualityScaleFactor(nativeLoader, value); }
        }

        /// <summary>
        /// The sample rate models will be run at. WaveNet and Linear models are adapted to it if it is a multiple of their own.
        /// 48000 by default.
        /// </summary>
        public int ExternalSampleRate
        {
            get { return NativeApi.GetExternalSampleRate(nativeLoader); }
            set
            {
                ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);

                NativeApi.Check(NativeApi.SetExternalSampleRate(nativeLoader, value));
            }
        }

        public bool SupportsLSTMModelLoadMode(EModelLoadMode mode)
        {
            return NativeApi.SupportsLSTMLoadMode(nativeLoader, (int)mode);
        }

        public bool SupportsWaveNetModelLoadMode(EModelLoadMode mode)
        {
            return NativeApi.SupportsWaveNetLoadMode(nativeLoader, (int)mode);
        }

        /// <summary>
        /// Returns false, and changes nothing, if the mode isn't supported
        /// </summary>
        public bool SetLSTMModelLoadMode(EModelLoadMode mode)
        {
            return NativeApi.SetLSTMLoadMode(nativeLoader, (int)mode);
        }

        /// <summary>
        /// Returns false, and changes nothing, if the mode isn't supported
        /// </summary>
        public bool SetWaveNetModelLoadMode(EModelLoadMode mode)
        {
            return NativeApi.SetWaveNetLoadMode(nativeLoader, (int)mode);
        }

        /// <summary>
        /// The same as setting DefaultMaxAudioBufferSize
        /// </summary>
        public void SetDefaultMaxAudioBufferSize(int bufferSize)
        {
            DefaultMaxAudioBufferSize = bufferSize;
        }

        /// <summary>
        /// Loads a model file: .nam, .json or .aidax. Without doPrewarm, call the model's Prewarm() before using it.
        /// </summary>
        /// <exception cref="FileNotFoundException">The file doesn't exist</exception>
        /// <exception cref="InvalidDataException">The file isn't a model, or isn't one that is supported</exception>
        public NeuralModel CreateModelFromFile(string modelPath, bool doPrewarm = true)
        {
            if (!File.Exists(modelPath))
                throw new FileNotFoundException("Model file does not exist", modelPath);

            return CreateModel(NativeApi.CreateModelFromFileUtf8(nativeLoader, modelPath, doPrewarm));
        }

        /// <summary>
        /// Loads a model from the contents of a model file
        /// </summary>
        /// <param name="data">The contents</param>
        /// <param name="extension">The extension the file would have, with its dot: ".nam", ".json" or ".aidax"</param>
        /// <param name="doPrewarm">Without it, call the model's Prewarm() before using it</param>
        /// <exception cref="InvalidDataException">The data isn't a model, or isn't one that is supported</exception>
        public NeuralModel CreateModelFromMemory(ReadOnlySpan<byte> data, string extension, bool doPrewarm = true)
        {
            // An empty span has no address
            if (data.IsEmpty)
                throw new InvalidDataException("Model data is empty");

            ArgumentNullException.ThrowIfNull(extension);

            fixed (byte* dataPtr = data)
            {
                return CreateModel(NativeApi.CreateModelFromMemory(nativeLoader, dataPtr, (nuint)data.Length, extension, doPrewarm));
            }
        }

        /// <summary>
        /// Loads a model from a stream, from its current position to its end. See CreateModelFromMemory().
        /// </summary>
        public NeuralModel CreateModelFromStream(Stream stream, string extension, bool doPrewarm = true)
        {
            using MemoryStream data = new();

            stream.CopyTo(data);

            return CreateModelFromMemory(data.GetBuffer().AsSpan(0, (int)data.Length), extension, doPrewarm);
        }

        static NeuralModel CreateModel(ModelHandle nativeModel)
        {
            if (nativeModel.IsInvalid)
                throw new InvalidDataException(NativeApi.GetLastError());

            return new NeuralModel(nativeModel);
        }

        public void Dispose()
        {
            nativeLoader.Dispose();

            GC.SuppressFinalize(this);
        }
    }
}
