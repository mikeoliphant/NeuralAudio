// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// NeuralAudio's C API, for C# (NeuralAudioCSharp) and other languages that can call C.
//
// C++ exceptions never cross this boundary. Functions that can fail return NULL or false, and GetNeuralAudioLastError()
// then says why, for the calling thread.
//
// Loading a model, SetMaxAudioBufferSize() and PrewarmModel() are not real-time safe. Process() is, and so is
// SetQualityScaleFactor() if IsQualityChangeRealtimeSafe() says so. A model must only be used by one thread at a time. It
// doesn't need its loader once it is loaded.
//
// Functions that return text copy it to a buffer (UTF-8, always null terminated, cut off if it doesn't fit) and return its
// full length, without the terminator. Call them with a NULL buffer and a size of 0 to get the length.

#include <stdbool.h>
#include <stddef.h>

#ifdef _WIN32
#ifdef NEURALAUDIO_CAPI_EXPORTS
#define NA_EXTERN extern __declspec(dllexport)
#else
#define NA_EXTERN extern __declspec(dllimport)
#endif
#else
#define NA_EXTERN extern __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NeuralModel NeuralModel;
typedef struct NeuralModelLoader NeuralModelLoader;

// How a model is run (EModelLoadMode in NeuralModel.h)
enum NeuralAudioModelLoadMode
{
	NEURALAUDIO_LOAD_MODE_INTERNAL = 0,
	NEURALAUDIO_LOAD_MODE_RTNEURAL = 1,
	NEURALAUDIO_LOAD_MODE_NAMCORE = 2
};

// When the sub-models of a composite model are initialized (ECompositeModelLoadMode in NeuralModel.h)
enum NeuralAudioCompositeModelLoadMode
{
	NEURALAUDIO_COMPOSITE_LOAD_ALL = 0,
	NEURALAUDIO_COMPOSITE_LOAD_ON_DEMAND = 1
};

// Library

// "major.minor.patch"
NA_EXTERN const char* GetNeuralAudioVersion(void);

// What this build of the library was compiled for: "avx2", "avx", "sse2", "neon" or "scalar"
NA_EXTERN const char* GetNeuralAudioInstructionSet(void);

// Why this thread's last failed call failed ("" if none has). Valid until the thread's next failed call.
NA_EXTERN const char* GetNeuralAudioLastError(void);

// Loader

NA_EXTERN NeuralModelLoader* CreateLoader(void);

NA_EXTERN void DeleteLoader(NeuralModelLoader* loader);

// These two return false if the library wasn't built with support for the mode
NA_EXTERN bool SetLSTMLoadMode(NeuralModelLoader* loader, int loadMode);

NA_EXTERN bool SetWaveNetLoadMode(NeuralModelLoader* loader, int loadMode);

NA_EXTERN bool SupportsLSTMLoadMode(NeuralModelLoader* loader, int loadMode);

NA_EXTERN bool SupportsWaveNetLoadMode(NeuralModelLoader* loader, int loadMode);

NA_EXTERN int GetCompositeModelLoadMode(NeuralModelLoader* loader);

NA_EXTERN bool SetCompositeModelLoadMode(NeuralModelLoader* loader, int loadMode);

NA_EXTERN float GetAudioInputLevelDBu(NeuralModelLoader* loader);

NA_EXTERN void SetAudioInputLevelDBu(NeuralModelLoader* loader, float audioDBu);

NA_EXTERN int GetDefaultMaxAudioBufferSize(NeuralModelLoader* loader);

NA_EXTERN bool SetDefaultMaxAudioBufferSize(NeuralModelLoader* loader, int maxSize);

NA_EXTERN float GetDefaultQualityScaleFactor(NeuralModelLoader* loader);

NA_EXTERN void SetDefaultQualityScaleFactor(NeuralModelLoader* loader, float scaleFactor);

NA_EXTERN int GetExternalSampleRate(NeuralModelLoader* loader);

NA_EXTERN bool SetExternalSampleRate(NeuralModelLoader* loader, int sampleRate);

// Models

// The path is in the platform's wchar_t: UTF-16 on Windows, UTF-32 elsewhere
NA_EXTERN NeuralModel* CreateModelFromFile(NeuralModelLoader* loader, const wchar_t* modelPath);

// The same on every platform. Without doPrewarm, call PrewarmModel() before using the model.
NA_EXTERN NeuralModel* CreateModelFromFileUtf8(NeuralModelLoader* loader, const char* modelPath, bool doPrewarm);

// From the contents of a model file. extension is the one the file would have, with its dot: ".nam", ".json" or ".aidax".
NA_EXTERN NeuralModel* CreateModelFromMemory(NeuralModelLoader* loader, const char* data, size_t dataSize, const char* extension, bool doPrewarm);

NA_EXTERN void DeleteModel(NeuralModel* model);

NA_EXTERN int GetLoadMode(NeuralModel* model);

NA_EXTERN bool IsStatic(NeuralModel* model);

NA_EXTERN bool SetMaxAudioBufferSize(NeuralModel* model, int maxSize);

// The loader's audio input level is the default
NA_EXTERN float GetModelAudioInputLevelDBu(NeuralModel* model);

NA_EXTERN void SetModelAudioInputLevelDBu(NeuralModel* model, float audioDBu);

NA_EXTERN float GetRecommendedInputDBAdjustment(NeuralModel* model);

NA_EXTERN float GetRecommendedOutputDBAdjustment(NeuralModel* model);

NA_EXTERN float GetSampleRate(NeuralModel* model);

// -1 if it is unknown or not fixed
NA_EXTERN int GetReceptiveFieldSize(NeuralModel* model);

// Empty if the model file doesn't have one
NA_EXTERN size_t GetModelVersion(NeuralModel* model, char* buffer, size_t bufferSize);

// The field's value as JSON text (so a string has quotes around it), or empty if the model doesn't have the field
NA_EXTERN size_t GetModelMetadata(NeuralModel* model, const char* fieldName, char* buffer, size_t bufferSize);

NA_EXTERN bool HasQualityScaling(NeuralModel* model);

NA_EXTERN float GetQualityScaleFactor(NeuralModel* model);

NA_EXTERN bool IsQualityChangeRealtimeSafe(NeuralModel* model, float scaleFactor);

NA_EXTERN bool SetQualityScaleFactor(NeuralModel* model, float scaleFactor);

// Runs silence through the model, so that it is settled when the audio starts
NA_EXTERN bool PrewarmModel(NeuralModel* model);

// input and output can be the same buffer
NA_EXTERN void Process(NeuralModel* model, const float* input, float* output, size_t numSamples);

#ifdef __cplusplus
}
#endif
