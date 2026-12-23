// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#include "NeuralAudioCApi.h"
#include "NeuralModel.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <string>

struct NeuralModel
{
	std::unique_ptr<NeuralAudio::NeuralModel> model;
};

struct NeuralModelLoader
{
	NeuralAudio::NeuralModelLoader loader;
};

static thread_local std::string lastError;

static void SetLastError(const char* message) noexcept
{
	try
	{
		lastError = message;
	}
	catch (...)
	{
		lastError.clear();
	}
}

// Runs action, returning its result, or failResult (and setting the last error) if it throws
template <typename Result, typename Action>
static Result Guard(Result failResult, Action&& action) noexcept
{
	try
	{
		return action();
	}
	catch (const std::exception& e)
	{
		SetLastError(e.what());
	}
	catch (...)
	{
		SetLastError("Unknown error");
	}

	return failResult;
}

static bool Fail(const char* message)
{
	SetLastError(message);

	return false;
}

static bool IsValidLoadMode(int loadMode)
{
	return (loadMode >= NeuralAudio::EModelLoadMode::Internal) && (loadMode <= NeuralAudio::EModelLoadMode::NAMCore);
}

static NeuralModel* WrapModel(NeuralAudio::NeuralModel* newModel)
{
	std::unique_ptr<NeuralAudio::NeuralModel> model(newModel);

	if (model == nullptr)
	{
		Fail("Not a supported model type");

		return nullptr;
	}

	return new NeuralModel{ std::move(model) };
}

static NeuralModel* LoadModelFile(NeuralModelLoader* loader, const std::filesystem::path& modelPath, bool doPrewarm)
{
	if (!std::filesystem::exists(modelPath))
	{
		Fail("Model file does not exist");

		return nullptr;
	}

	return WrapModel(loader->loader.CreateFromFile(modelPath, doPrewarm));
}

static std::filesystem::path PathFromUtf8(const char* path)
{
	return std::filesystem::path(reinterpret_cast<const char8_t*>(path));
}

static size_t CopyText(const std::string& text, char* buffer, size_t bufferSize)
{
	if ((buffer != nullptr) && (bufferSize > 0))
	{
		const size_t length = std::min(text.size(), bufferSize - 1);

		std::memcpy(buffer, text.data(), length);
		buffer[length] = 0;
	}

	return text.size();
}

// Library

const char* GetNeuralAudioVersion(void)
{
	return NeuralAudio::GetVersion();
}

const char* GetNeuralAudioInstructionSet(void)
{
#if defined(__AVX2__)
	return "avx2";
#elif defined(__AVX__)
	return "avx";
#elif defined(__SSE2__) || defined(_M_X64)
	return "sse2";
#elif defined(__ARM_NEON) || defined(_M_ARM64)
	return "neon";
#else
	return "scalar";
#endif
}

const char* GetNeuralAudioLastError(void)
{
	return lastError.c_str();
}

// Loader

NeuralModelLoader* CreateLoader(void)
{
	return Guard<NeuralModelLoader*>(nullptr, [] { return new NeuralModelLoader(); });
}

void DeleteLoader(NeuralModelLoader* loader)
{
	delete loader;
}

bool SetLSTMLoadMode(NeuralModelLoader* loader, int loadMode)
{
	if (!SupportsLSTMLoadMode(loader, loadMode))
		return Fail("Load mode is not supported for LSTM models");

	return loader->loader.SetLSTMLoadMode((NeuralAudio::EModelLoadMode)loadMode);
}

bool SetWaveNetLoadMode(NeuralModelLoader* loader, int loadMode)
{
	if (!SupportsWaveNetLoadMode(loader, loadMode))
		return Fail("Load mode is not supported for WaveNet models");

	return loader->loader.SetWaveNetLoadMode((NeuralAudio::EModelLoadMode)loadMode);
}

bool SupportsLSTMLoadMode(NeuralModelLoader* loader, int loadMode)
{
	return IsValidLoadMode(loadMode) && loader->loader.SupportsLSTMLoadMode((NeuralAudio::EModelLoadMode)loadMode);
}

bool SupportsWaveNetLoadMode(NeuralModelLoader* loader, int loadMode)
{
	return IsValidLoadMode(loadMode) && loader->loader.SupportsWaveNetLoadMode((NeuralAudio::EModelLoadMode)loadMode);
}

int GetCompositeModelLoadMode(NeuralModelLoader* loader)
{
	return loader->loader.GetCompositeModelLoadMode();
}

bool SetCompositeModelLoadMode(NeuralModelLoader* loader, int loadMode)
{
	if ((loadMode != NeuralAudio::ECompositeModelLoadMode::LoadAll) && (loadMode != NeuralAudio::ECompositeModelLoadMode::OnDemand))
		return Fail("Not a composite model load mode");

	loader->loader.SetCompositeModelLoadMode((NeuralAudio::ECompositeModelLoadMode)loadMode);

	return true;
}

float GetAudioInputLevelDBu(NeuralModelLoader* loader)
{
	return loader->loader.GetAudioInputLevelDBu();
}

void SetAudioInputLevelDBu(NeuralModelLoader* loader, float audioDBu)
{
	loader->loader.SetAudioInputLevelDBu(audioDBu);
}

int GetDefaultMaxAudioBufferSize(NeuralModelLoader* loader)
{
	return loader->loader.GetDefaultMaxAudioBufferSize();
}

bool SetDefaultMaxAudioBufferSize(NeuralModelLoader* loader, int maxSize)
{
	if (maxSize < 1)
		return Fail("Audio buffer size must be at least 1");

	loader->loader.SetDefaultMaxAudioBufferSize(maxSize);

	return true;
}

float GetDefaultQualityScaleFactor(NeuralModelLoader* loader)
{
	return loader->loader.GetDefaultQualityScaleFactor();
}

void SetDefaultQualityScaleFactor(NeuralModelLoader* loader, float scaleFactor)
{
	loader->loader.SetDefaultQualityScaleFactor(scaleFactor);
}

int GetExternalSampleRate(NeuralModelLoader* loader)
{
	return loader->loader.GetExternalSampleRate();
}

bool SetExternalSampleRate(NeuralModelLoader* loader, int sampleRate)
{
	if (sampleRate < 1)
		return Fail("Sample rate must be at least 1");

	loader->loader.SetExternalSampleRate(sampleRate);

	return true;
}

// Models

NeuralModel* CreateModelFromFile(NeuralModelLoader* loader, const wchar_t* modelPath)
{
	return Guard<NeuralModel*>(nullptr, [&] { return LoadModelFile(loader, modelPath, true); });
}

NeuralModel* CreateModelFromFileUtf8(NeuralModelLoader* loader, const char* modelPath, bool doPrewarm)
{
	return Guard<NeuralModel*>(nullptr, [&] { return LoadModelFile(loader, PathFromUtf8(modelPath), doPrewarm); });
}

NeuralModel* CreateModelFromMemory(NeuralModelLoader* loader, const char* data, size_t dataSize, const char* extension, bool doPrewarm)
{
	return Guard<NeuralModel*>(nullptr, [&]
	{
		std::istringstream stream(std::string(data, dataSize));

		return WrapModel(loader->loader.CreateFromStream(stream, PathFromUtf8(extension), doPrewarm));
	});
}

void DeleteModel(NeuralModel* model)
{
	delete model;
}

int GetLoadMode(NeuralModel* model)
{
	return model->model->GetLoadMode();
}

bool IsStatic(NeuralModel* model)
{
	return model->model->IsStatic();
}

bool SetMaxAudioBufferSize(NeuralModel* model, int maxSize)
{
	if (maxSize < 1)
		return Fail("Audio buffer size must be at least 1");

	return Guard(false, [&]
	{
		model->model->SetMaxAudioBufferSize(maxSize);

		return true;
	});
}

float GetModelAudioInputLevelDBu(NeuralModel* model)
{
	return model->model->GetAudioInputLevelDBu();
}

void SetModelAudioInputLevelDBu(NeuralModel* model, float audioDBu)
{
	model->model->SetAudioInputLevelDBu(audioDBu);
}

float GetRecommendedInputDBAdjustment(NeuralModel* model)
{
	return model->model->GetRecommendedInputDBAdjustment();
}

float GetRecommendedOutputDBAdjustment(NeuralModel* model)
{
	return model->model->GetRecommendedOutputDBAdjustment();
}

float GetSampleRate(NeuralModel* model)
{
	return model->model->GetSampleRate();
}

int GetReceptiveFieldSize(NeuralModel* model)
{
	return model->model->GetReceptiveFieldSize();
}

size_t GetModelVersion(NeuralModel* model, char* buffer, size_t bufferSize)
{
	return Guard<size_t>(0, [&] { return CopyText(model->model->GetModelVersion(), buffer, bufferSize); });
}

size_t GetModelMetadata(NeuralModel* model, const char* fieldName, char* buffer, size_t bufferSize)
{
	return Guard<size_t>(0, [&] { return CopyText(model->model->GetMetadata(fieldName), buffer, bufferSize); });
}

bool HasQualityScaling(NeuralModel* model)
{
	return model->model->HasQualityScaling();
}

float GetQualityScaleFactor(NeuralModel* model)
{
	return model->model->GetQualityScaleFactor();
}

bool IsQualityChangeRealtimeSafe(NeuralModel* model, float scaleFactor)
{
	return model->model->IsQualityChangeRealtimeSafe(scaleFactor);
}

bool SetQualityScaleFactor(NeuralModel* model, float scaleFactor)
{
	return Guard(false, [&]
	{
		model->model->SetQualityScaleFactor(scaleFactor);

		return true;
	});
}

bool PrewarmModel(NeuralModel* model)
{
	return Guard(false, [&]
	{
		model->model->Prewarm();

		return true;
	});
}

void Process(NeuralModel* model, const float* input, float* output, size_t numSamples)
{
	model->model->Process(input, output, numSamples);
}
