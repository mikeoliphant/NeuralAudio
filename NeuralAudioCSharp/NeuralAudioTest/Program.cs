// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

using System.Diagnostics;
using System.Text;

namespace NeuralAudioTest
{
    using NeuralAudio;

    // Tests the C# API, and the C API under it. Takes the folder with the models (Utils/Models), or uses its own copy.
    internal class Program
    {
        const int BlockSize = 64;

        static int numFailed = 0;

        static int Main(string[] args)
        {
            string models = (args.Length > 0) ? args[0] : Path.Combine(AppContext.BaseDirectory, "Models");

            Console.WriteLine($"NeuralAudio {NeuralAudioLibrary.Version}, {NeuralAudioLibrary.LoadedLibrary} ({NeuralAudioLibrary.InstructionSet})");

            bool isAvx2 = NeuralAudioLibrary.LoadedLibrary == NeuralAudioLibrary.Avx2Name;

            Check("the library is the build it says it is", isAvx2 == (NeuralAudioLibrary.InstructionSet == "avx2"));

            if (Environment.GetEnvironmentVariable(NeuralAudioLibrary.ForceBaselineVariable) == "1")
                Check("the baseline build can be forced", !isAvx2);

            TestLoaderSettings();
            TestModels(models);
            TestModelProperties(models);
            TestQualityScaling(models);
            TestLoading(models);
            TestErrors(models);

            Console.WriteLine((numFailed == 0) ? "All passed" : $"{numFailed} FAILED");

            return (numFailed == 0) ? 0 : 1;
        }

        static void Check(string name, bool passed)
        {
            if (passed)
                return;

            Console.WriteLine($"FAILED: {name}");

            numFailed++;
        }

        static void CheckThrows<T>(string name, Action action) where T : Exception
        {
            try
            {
                action();
            }
            catch (T exception)
            {
                Check($"{name}: has a message", exception.Message.Length > 0);

                return;
            }
            catch (Exception exception)
            {
                Check($"{name}: threw {exception.GetType().Name}, not {typeof(T).Name}", false);

                return;
            }

            Check($"{name}: didn't throw", false);
        }

        // A decaying low note, in blocks
        static float[] Render(NeuralModel model, int numBlocks = 100)
        {
            float[] audio = new float[numBlocks * BlockSize];

            for (int i = 0; i < audio.Length; i++)
                audio[i] = 0.5f * MathF.Sin(i * 0.0144f) * MathF.Exp(-i / 4800.0f);

            for (int i = 0; i < audio.Length; i += BlockSize)
            {
                Span<float> block = audio.AsSpan(i, BlockSize);

                model.Process(block, block);
            }

            return audio;
        }

        static double RelativeError(float[] reference, float[] audio)
        {
            double error = 0;
            double power = 0;

            for (int i = 0; i < reference.Length; i++)
            {
                error += Math.Pow(audio[i] - reference[i], 2);
                power += Math.Pow(reference[i], 2);
            }

            return Math.Sqrt(error / power);
        }

        static void TestLoaderSettings()
        {
            using NeuralModelLoader loader = new();

            Check("default composite load mode", loader.CompositeModelLoadMode == ECompositeModelLoadMode.LoadAll);
            Check("default input level", loader.AudioInputLevelDBu == 12);
            Check("default buffer size", loader.DefaultMaxAudioBufferSize == 128);
            Check("default quality", loader.DefaultQualityScaleFactor == 1);
            Check("default external sample rate", loader.ExternalSampleRate == 48000);

            loader.CompositeModelLoadMode = ECompositeModelLoadMode.OnDemand;
            loader.AudioInputLevelDBu = 15.5f;
            loader.DefaultMaxAudioBufferSize = 512;
            loader.DefaultQualityScaleFactor = 0.25f;
            loader.ExternalSampleRate = 96000;

            Check("composite load mode", loader.CompositeModelLoadMode == ECompositeModelLoadMode.OnDemand);
            Check("input level", loader.AudioInputLevelDBu == 15.5f);
            Check("buffer size", loader.DefaultMaxAudioBufferSize == 512);
            Check("quality", loader.DefaultQualityScaleFactor == 0.25f);
            Check("external sample rate", loader.ExternalSampleRate == 96000);

            Check("RTNeural WaveNet isn't supported", !loader.SupportsWaveNetModelLoadMode(EModelLoadMode.RTNeural));
            Check("setting it is refused", !loader.SetWaveNetModelLoadMode(EModelLoadMode.RTNeural));
            Check("internal LSTM is supported", loader.SetLSTMModelLoadMode(EModelLoadMode.Internal));
            Check("a load mode that doesn't exist is refused", !loader.SetLSTMModelLoadMode((EModelLoadMode)17));
        }

        // Every model runs, without allocating, and like NAM Core if that is built in
        static void TestModels(string models)
        {
            foreach (string path in Directory.GetFiles(models).Where(file => Path.GetExtension(file) is ".nam" or ".json").Order())
            {
                string name = Path.GetFileName(path);

                using NeuralModelLoader loader = new();
                using NeuralModel model = loader.CreateModelFromFile(path);

                float[] output = Render(model);

                Check($"{name}: output is finite", output.All(float.IsFinite));
                Check($"{name}: output isn't silent", output.Any(sample => MathF.Abs(sample) > 0.01f));

                float[] block = new float[BlockSize];

                model.Process(block, block);

                long allocated = GC.GetAllocatedBytesForCurrentThread();
                long start = Stopwatch.GetTimestamp();

                for (int i = 0; i < 1000; i++)
                    model.Process(block, block);

                double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
                allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;

                Check($"{name}: processing doesn't allocate ({allocated} bytes)", allocated == 0);

                string comparison = "";

                if ((Path.GetExtension(path) == ".nam") && loader.SetWaveNetModelLoadMode(EModelLoadMode.NAMCore))
                {
                    using NeuralModel reference = loader.CreateModelFromFile(path);

                    if (reference.LoadMode == EModelLoadMode.NAMCore)
                    {
                        // The implementations prewarm LSTM models for different times, and what is left of that fades slowly:
                        // compare after both have run the same audio for a while
                        double error = 0;

                        for (int i = 0; i < 5; i++)
                            error = RelativeError(Render(reference), Render(model));

                        Check($"{name}: matches NAM Core ({error:g2})", error < 1e-4);

                        comparison = $", differs from NAM Core by {error:g2}";
                    }
                }

                Console.WriteLine($"{name}: {model.LoadMode}{(model.IsStatic ? " static" : "")}, {1000 * BlockSize / 48000.0 / seconds:f0}x real time{comparison}");
            }
        }

        static void TestModelProperties(string models)
        {
            using NeuralModelLoader loader = new() { AudioInputLevelDBu = 15 };
            using NeuralModel model = loader.CreateModelFromFile(Path.Combine(models, "BossWN-standard.nam"));

            Check("sample rate", model.SampleRate == 48000);
            Check("receptive field", model.ReceptiveFieldSize > 1000);
            Check($"model version ({model.ModelVersion})", model.ModelVersion.StartsWith("0."));
            Check("input level comes from the loader", model.AudioInputLevelDBu == 15);

            float adjustment = model.RecommendedInputDBAdjustment;

            model.AudioInputLevelDBu = 18;

            Check("input adjustment follows the input level", Math.Abs(model.RecommendedInputDBAdjustment - adjustment - 3) < 0.001f);

            string loudness = model.GetMetadata("loudness");

            Check($"metadata ({loudness})", float.TryParse(loudness, System.Globalization.CultureInfo.InvariantCulture, out float loudnessDB) &&
                (Math.Abs(model.RecommendedOutputDBAdjustment - (-18 - loudnessDB)) < 0.001f));
            Check("missing metadata is empty", model.GetMetadata("no such field") == "");

            model.SetMaxAudioBufferSize(1024);

            Check("quality scaling isn't supported", !model.HasQualityScaling);

            using NeuralModel lstm = loader.CreateModelFromFile(Path.Combine(models, "BossLSTM-1x16.nam"));

            Check("LSTM has no fixed receptive field", lstm.ReceptiveFieldSize == -1);
        }

        static void TestQualityScaling(string models)
        {
            string path = Path.Combine(models, "BossWN-a2.nam");

            using NeuralModelLoader loader = new();
            using NeuralModel model = loader.CreateModelFromFile(path);

            Check("quality scaling is supported", model.HasQualityScaling);
            Check("starts at the default quality", model.QualityScaleFactor == 1);
            Check("changing the quality is real-time safe", model.IsQualityChangeRealtimeSafe(0));

            float[] full = Render(model);

            model.QualityScaleFactor = 0;

            Check("quality is set", model.QualityScaleFactor == 0);
            Check("quality changes the output", RelativeError(full, Render(model)) > 1e-4);

            loader.CompositeModelLoadMode = ECompositeModelLoadMode.OnDemand;

            using NeuralModel onDemand = loader.CreateModelFromFile(path);

            Check("on demand, changing the quality isn't real-time safe", !onDemand.IsQualityChangeRealtimeSafe(0));

            onDemand.QualityScaleFactor = 0;
            onDemand.QualityScaleFactor = 1;

            Check("on demand, it is after the first time", onDemand.IsQualityChangeRealtimeSafe(0));
        }

        // The ways to load a model all give the same one
        static void TestLoading(string models)
        {
            string path = Path.Combine(models, "BossWN-nano.nam");

            using NeuralModelLoader loader = new();
            using NeuralModel model = loader.CreateModelFromFile(path);

            float[] expected = Render(model);

            using NeuralModel fromMemory = loader.CreateModelFromMemory(File.ReadAllBytes(path), ".nam");

            Check("from memory", Render(fromMemory).SequenceEqual(expected));

            using FileStream stream = File.OpenRead(path);
            using NeuralModel fromStream = loader.CreateModelFromStream(stream, ".nam");

            Check("from a stream", Render(fromStream).SequenceEqual(expected));

            using NeuralModel prewarmedLater = loader.CreateModelFromFile(path, doPrewarm: false);

            prewarmedLater.Prewarm();

            Check("prewarmed later", Render(prewarmedLater).SequenceEqual(expected));

            string folder = Path.Combine(Path.GetTempPath(), $"NeuralAudioTest-{Guid.NewGuid()}");
            string unicodePath = Path.Combine(folder, "Größe 音 🎸.nam");

            Directory.CreateDirectory(folder);

            try
            {
                File.Copy(path, unicodePath);

                using NeuralModel fromUnicodePath = loader.CreateModelFromFile(unicodePath);

                Check("from a path that isn't ASCII", Render(fromUnicodePath).SequenceEqual(expected));
            }
            finally
            {
                Directory.Delete(folder, true);
            }

            // The model doesn't need its loader
            NeuralModelLoader shortLived = new();
            using NeuralModel survivor = shortLived.CreateModelFromFile(path);

            shortLived.Dispose();

            survivor.SetMaxAudioBufferSize(256);
            survivor.Prewarm();

            Check("after its loader is disposed", Render(survivor).SequenceEqual(expected));
        }

        static void TestErrors(string models)
        {
            using NeuralModelLoader loader = new();

            byte[] Text(string text) => Encoding.UTF8.GetBytes(text);

            CheckThrows<FileNotFoundException>("missing file", () => loader.CreateModelFromFile("no such file.nam"));
            CheckThrows<InvalidDataException>("empty data", () => loader.CreateModelFromMemory([], ".nam"));
            CheckThrows<InvalidDataException>("not JSON", () => loader.CreateModelFromMemory(Text("This is not a model"), ".nam"));
            CheckThrows<InvalidDataException>("not a model", () => loader.CreateModelFromMemory(Text("{}"), ".nam"));
            CheckThrows<InvalidDataException>("unknown extension", () => loader.CreateModelFromMemory(Text("{}"), ".txt"));
            CheckThrows<InvalidDataException>("unknown sub-model", () => loader.CreateModelFromMemory(Text(
                """
                { "version": "0.5.4", "architecture": "SlimmableContainer", "config": { "submodels": [
                { "max_value": 1.0, "model": { "version": "0.5.4", "architecture": "Unknown", "config": {}, "weights": [] } } ] } }
                """), ".nam"));
            CheckThrows<ArgumentOutOfRangeException>("buffer size of 0", () => loader.DefaultMaxAudioBufferSize = 0);

            NeuralModel model = loader.CreateModelFromFile(Path.Combine(models, "BossWN-nano.nam"));

            CheckThrows<ArgumentException>("output too short", () => model.Process(new float[64], new float[32]));
            CheckThrows<ArgumentOutOfRangeException>("more samples than there are", () => model.Process(new float[64], new float[64], 128));

            model.Dispose();
            model.Dispose();

            CheckThrows<ObjectDisposedException>("disposed model", () => model.Process(new float[64], new float[64]));
        }
    }
}
