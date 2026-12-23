# NeuralAudio for .NET

Runs neural network models of guitar amplifiers and effects in real time: [Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler) (NAM) A1 and A2 models, and [RTNeural](https://github.com/jatinchowdhury18/RTNeural) keras models. It is a C# API for the [NeuralAudio](https://github.com/mikeoliphant/NeuralAudio) C++ library.

```csharp
using NeuralAudio;

using NeuralModelLoader loader = new() { DefaultMaxAudioBufferSize = 512 };
using NeuralModel model = loader.CreateModelFromFile("MyAmp.nam");

model.Process(input, output);   // Spans of float, mono. They can be the same memory.
```

Loading throws `FileNotFoundException` if there is no such file, and `InvalidDataException` if it isn't a model that is supported. Models can also be loaded with `CreateModelFromStream()` and `CreateModelFromMemory()`.

`Process()` doesn't allocate memory. Loading, `SetMaxAudioBufferSize()` and `Prewarm()` are not real-time safe. Use a model from one thread at a time.

Everything in the C++ API is available: see its [README](https://github.com/mikeoliphant/NeuralAudio#api-overview) for what the settings do.

| C++ | C# |
|---|---|
| `loader.SetWaveNetLoadMode()`, `SetLSTMLoadMode()` | `loader.SetWaveNetModelLoadMode()`, `SetLSTMModelLoadMode()` |
| `loader.SetExternalSampleRate()` | `loader.ExternalSampleRate` |
| `loader.SetDefaultQualityScaleFactor()` | `loader.DefaultQualityScaleFactor` |
| `loader.SetCompositeModelLoadMode()` | `loader.CompositeModelLoadMode` |
| `loader.SetAudioInputLevelDBu()` | `loader.AudioInputLevelDBu` |
| `model->SetQualityScaleFactor()` | `model.QualityScaleFactor` |
| `model->GetRecommendedInputDBAdjustment()` | `model.RecommendedInputDBAdjustment` |
| `model->GetMetadata()` | `model.GetMetadata()` |

## The native library

On x64 there are two builds, and the one for AVX2 is used if the CPU has AVX2 and FMA. `NeuralAudioLibrary.LoadedLibrary` says which one was loaded. To use the other one anyway, set `NeuralAudioLibrary.ForceBaseline` before using anything else, or the environment variable `NEURALAUDIO_FORCE_BASELINE` to 1.

## Building it yourself

Build NeuralAudio with CMake first, in its `build` folder. The C# project takes the native libraries from there. Clang gives the fastest code, on Windows too:

```
cmake -G "Visual Studio 18 2026" -A x64 -T ClangCL -DMULTIFRAME_8X8_CONVOLUTION=0 -DBUILD_INTERNAL_STATIC_LSTM=ON ..
cmake --build . --config Release -j4
```

`MULTIFRAME_8X8_CONVOLUTION=0` lets each of the two builds use what suits it.
