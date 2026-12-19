// SPDX-FileCopyrightText: 2024 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <list>
#include <fstream>
#include "NeuralModel.h"
#ifdef BUILD_NAMCORE
#include "NAMModel.h"
#endif
#ifdef BUILD_RTNEURAL
#ifdef BUILD_STATIC_RTNEURAL
#include "RTNeuralLoader.h"
#endif
#include "RTNeuralModel.h"
#endif
#include "InternalModel.h"
#include "LinearModel.h"
#include "CompositeModel.h"
#include "SequentialModel.h"

#ifndef NEURALAUDIO_VERSION
#define NEURALAUDIO_VERSION "unknown"
#endif

namespace NeuralAudio
{
	const char* GetVersion()
	{
		return NEURALAUDIO_VERSION;
	}

	static bool modelDefsAreLoaded;

	static std::list<InternalWaveNetDefinitionBase*> internalWavenetModelDefs;
	static std::list<InternalLSTMDefinitionBase*> internalLSTMModelDefs;

	static void EnsureModelDefsAreLoaded()
	{
		if (!modelDefsAreLoaded)
		{
#ifdef BUILD_INTERNAL_STATIC_WAVENET
			internalWavenetModelDefs.push_back(new InternalA1WaveNetDefinitionT<16, 8>);	// Standard
			internalWavenetModelDefs.push_back(new InternalA1WaveNetDefinitionT<12, 6>);	// Lite
			internalWavenetModelDefs.push_back(new InternalA1WaveNetDefinitionT<8, 4>);	// Feather
			internalWavenetModelDefs.push_back(new InternalA1WaveNetDefinitionT<4, 2>);	// Nano
#endif

#ifdef BUILD_INTERNAL_STATIC_LSTM
			internalLSTMModelDefs.push_back(new InternalLSTMDefinitionT<1, 8>);
			internalLSTMModelDefs.push_back(new InternalLSTMDefinitionT<1, 12>);
			internalLSTMModelDefs.push_back(new InternalLSTMDefinitionT<1, 16>);
			internalLSTMModelDefs.push_back(new InternalLSTMDefinitionT<1, 24>);
			internalLSTMModelDefs.push_back(new InternalLSTMDefinitionT<2, 8>);
			internalLSTMModelDefs.push_back(new InternalLSTMDefinitionT<2, 12>);
			internalLSTMModelDefs.push_back(new InternalLSTMDefinitionT<2, 16>);
#endif

#ifdef BUILD_STATIC_RTNEURAL
			EnsureRTNeuralModelDefsAreLoaded();
#endif

			modelDefsAreLoaded = true;
		}
	}

	static InternalWaveNetDefinitionBase* FindInternalWaveNetDefinition(size_t NumChannels, size_t HeadSize)
	{
		for (auto const& model : internalWavenetModelDefs)
		{
			if ((NumChannels == model->GetNumChannels()) && (HeadSize == model->GetHeadSize()))
				return model;
		}

		return nullptr;
	}

	static InternalLSTMDefinitionBase* FindInternalLSTMDefinition(size_t numLayers, size_t hiddenSize)
	{
		for (auto const& model : internalLSTMModelDefs)
		{
			if ((numLayers == model->GetNumLayers()) && (hiddenSize == model->GetHiddenSize()))
				return model;
		}

		return nullptr;
	}

	static std::vector<int> stdDilations = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 };
	static std::vector<int> liteDilations = { 1, 2, 4, 8, 16, 32, 64 };
	static std::vector<int> liteDilations2 = { 128, 256, 512, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 };

	static std::vector<int> a2KernelSizes = { 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 };
	static std::vector<int> a2Dilations = { 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239 };

	static bool CheckIntegerSequence(const nlohmann::json& sequenceJson, std::vector<int>& sequenceVector)
	{
		if (sequenceJson.size() != sequenceVector.size())
			return false;

		for (size_t i = 0; i < sequenceJson.size(); i++)
		{
			if (sequenceJson[i] != sequenceVector[i])
				return false;
		}

		return true;
	}

	static void OversampleNAMConfig(nlohmann::json& modelJson, int externalSampleRate)
	{
		std::string arch = modelJson.at("architecture");

		if ((arch != "WaveNet") && (arch != "Linear"))
			return;

		int modelSampleRate = 48000;

		if (modelJson.contains("sample_rate") && modelJson.at("sample_rate").is_number())
		{
			modelSampleRate = (int)modelJson.at("sample_rate").get<float>();
		}

		if (modelSampleRate == externalSampleRate)
			return;	// No oversampling required

		if ((externalSampleRate % modelSampleRate) != 0)
			return;	// Not an integer multiple

		int oversampleFactor = externalSampleRate / modelSampleRate;

		auto& config = modelJson.at("config");

		if (arch == "Linear")
		{
			config["dilation"] = oversampleFactor;

			return;
		}

		for (auto& layer : config.at("layers"))
		{
			for (auto& dilation : layer.at("dilations"))
			{
				dilation = dilation.get<int>() * oversampleFactor;
			}

			if (layer.contains("head"))
			{
				auto& head = layer.at("head");

				head["head_dilation"] = oversampleFactor;
			}
		}
	}

	bool NeuralModelLoader::SupportsWaveNetLoadMode(EModelLoadMode mode)
	{
		if (mode == EModelLoadMode::NAMCore)
#ifdef BUILD_NAMCORE
			return true;
#else
			return false;
#endif

		if (mode == EModelLoadMode::RTNeural)
			return false;

		return true;
	}

	bool NeuralModelLoader::SupportsLSTMLoadMode(EModelLoadMode mode)
	{
		if (mode == EModelLoadMode::NAMCore)
#ifdef BUILD_NAMCORE
			return true;
#else
			return false;
#endif

		return true;
	}

	bool NAMIsA2(std::string version)
	{
		int major = 0, minor = 0, patch = 0;
		char dot;
		std::stringstream ss(version);

		ss >> major >> dot >> minor >> dot >> patch;

		return (major > 0) || (minor > 5) || ((minor == 5) && (patch > 4));
	}

	bool ApproxEqual(float a, float b, float epsilon = 1e-5f)
	{
		return std::fabs(a - b) <= epsilon;
	}

	bool HasNonNull(const nlohmann::json& json, const char* name)
	{
		return json.contains(name) && !json.at(name).is_null();
	}

	// For optional parts of a layer, such as FiLMs, that can be left out, "false", or have an "active" flag
	bool IsActive(const nlohmann::json& json, const char* name, bool activeDefault)
	{
		if (!HasNonNull(json, name))
			return false;

		const auto& value = json.at(name);

		return value.is_boolean() ? value.get<bool>() : value.value("active", activeDefault);
	}

	// "activations" is a single activation, or a list with one for each layer
	bool AllActivations(const nlohmann::json& activations, bool (*isSupported)(const nlohmann::json&))
	{
		if (!activations.is_array())
			return isSupported(activations);

		return std::all_of(activations.begin(), activations.end(), isSupported);
	}

	bool IsInternalLeakyReLU(const nlohmann::json& activation)
	{
		if (activation.is_string())
			return activation == "LeakyReLU";

		return activation.is_object() && (activation.value("type", "") == "LeakyReLU") && ApproxEqual(activation.value("negative_slope", 0.01f), 0.01f);
	}

	// "Tanh" and "Fasttanh" are both run as WAVENET_MATH's Tanh
	bool IsInternalTanh(const nlohmann::json& activation)
	{
		const std::string type = activation.is_object() ? activation.value("type", "") : (activation.is_string() ? activation.get<std::string>() : "");

		return (type == "Tanh") || (type == "Fasttanh");
	}

	bool IsInternalActivation(const nlohmann::json& activation)
	{
		return IsInternalLeakyReLU(activation) || IsInternalTanh(activation);
	}

	bool IsGated(const nlohmann::json& layerConfig)
	{
		if (HasNonNull(layerConfig, "gating_mode"))
		{
			const auto& gatingMode = layerConfig.at("gating_mode");

			if (!gatingMode.is_array())
				return gatingMode != "none";

			return std::any_of(gatingMode.begin(), gatingMode.end(), [](const auto& gating) { return !gating.is_null() && (gating != "none"); });
		}

		return layerConfig.value("gated", false);
	}

	// Check if a model only uses the A2 features that the internal WaveNet supports: any number of layer arrays, channels,
	// kernel sizes, dilations and head sizes, with Tanh or LeakyReLU activations. Other features need NAM Core.
	bool NAMIsInternalA2(const nlohmann::json& modelJson)
	{
		if (!modelJson.contains("architecture") || (modelJson.at("architecture") != "WaveNet"))
			return false;

		if (!modelJson.contains("config"))
			return false;

		const auto& config = modelJson.at("config");

		if (HasNonNull(config, "head") || HasNonNull(config, "condition_dsp"))
			return false;

		if (config.value("in_channels", 1) != 1)
			return false;

		if (!config.contains("layers") || config.at("layers").empty())
			return false;

		// Each layer array's input is the output of the previous one, and its head input is the previous one's head output
		int inputSize = 1;
		int headInputSize = 0;

		for (const auto& layerConfig : config.at("layers"))
		{
			const int channels = layerConfig.value("channels", 0);

			if (channels < 1)
				return false;

			if ((layerConfig.value("input_size", 0) != inputSize) || (layerConfig.value("condition_size", 0) != 1))
				return false;

			if ((headInputSize != 0) && (channels != headInputSize))
				return false;

			if (layerConfig.value("bottleneck", channels) != channels)
				return false;

			if (!layerConfig.contains("dilations") || layerConfig.at("dilations").empty())
				return false;

			const size_t numLayers = layerConfig.at("dilations").size();

			if (layerConfig.contains("kernel_sizes") == layerConfig.contains("kernel_size"))
				return false;

			if (layerConfig.contains("kernel_sizes") && (layerConfig.at("kernel_sizes").size() != numLayers))
				return false;

			if (!layerConfig.contains("activation"))
				return false;

			const auto& activation = layerConfig.at("activation");

			if (activation.is_array() && (activation.size() != numLayers))
				return false;

			if (!AllActivations(activation, IsInternalActivation))
				return false;

			if (IsGated(layerConfig))
				return false;

			if (HasNonNull(layerConfig, "layer1x1"))
			{
				if (!IsActive(layerConfig, "layer1x1", true) || (layerConfig.at("layer1x1").value("groups", 1) != 1))
					return false;
			}

			if (IsActive(layerConfig, "head1x1", false))
				return false;

			for (auto& key : { "conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
								"activation_pre_film", "activation_post_film", "layer1x1_post_film", "head1x1_post_film" })
			{
				if (IsActive(layerConfig, key, true))
					return false;
			}

			if ((layerConfig.value("groups_input", 1) != 1) || (layerConfig.value("groups_input_mixin", 1) != 1))
				return false;

			if (HasNonNull(layerConfig, "slimmable"))
				return false;

			inputSize = channels;

			if (HasNonNull(layerConfig, "head"))
				headInputSize = layerConfig.at("head").value("out_channels", 0);
			else
				headInputSize = layerConfig.value("head_size", 0);

			if (headInputSize < 1)
				return false;
		}

		return headInputSize == 1;	// The last head output is the model output
	}

	// Check if a model matches one of the static A2 models
	bool NAMIsA2Standard(const nlohmann::json& modelJson)
	{
		if (!NAMIsInternalA2(modelJson))
			return false;

		const auto& layers = modelJson.at("config").at("layers");

		if (layers.size() != 1)
			return false;

		const auto& layerConfig = layers.at(0);

		const int channels = layerConfig.at("channels");

		if ((channels != 3) && (channels != 8))
			return false;

		if (!layerConfig.contains("kernel_sizes") || !CheckIntegerSequence(layerConfig.at("kernel_sizes"), a2KernelSizes))
			return false;

		if (!CheckIntegerSequence(layerConfig.at("dilations"), a2Dilations))
			return false;

		// The static models use the same activation for every layer
		const auto& activation = layerConfig.at("activation");

		if (!AllActivations(activation, IsInternalLeakyReLU) && !AllActivations(activation, IsInternalTanh))
			return false;

		if (!HasNonNull(layerConfig, "head"))
			return false;

		const auto& head = layerConfig.at("head");

		return (head.value("kernel_size", 16) == 16) && (head.value("head_dilation", 1) == 1) && head.value("bias", true);
	}

#ifdef BUILD_STATIC_INTERNAL_NAMA2
	// The activation is a template parameter because choosing it at run time was measurably slower (1.5-2.5% with 16 sample blocks)
	template <int NumChannels>
	static InternalModel* CreateStaticA2Model(EActivationType activation)
	{
		if (activation == EActivationType::Tanh)
			return new InternalWaveNetModelT<A2WaveNetModelT<NumChannels, EActivationType::Tanh>>();

		return new InternalWaveNetModelT<A2WaveNetModelT<NumChannels, EActivationType::LeakyReLU>>();
	}
#endif

	NeuralModel* NeuralModelLoader::CreateFromFile(const std::filesystem::path& modelPath, bool doPrewarm)
	{
		if (!std::filesystem::exists(modelPath))
			return nullptr;

		std::ifstream jsonStream(modelPath, std::ifstream::binary);

		return CreateFromStream(jsonStream, modelPath.extension(), doPrewarm);
	}


	NeuralModel* NeuralModelLoader::CreateFromStream(std::basic_istream<char>& jsonStream, const std::filesystem::path& extension, bool doPrewarm)
	{
		nlohmann::json modelJson;
		jsonStream >> modelJson;

		return CreateFromJson(modelJson, extension, doPrewarm);
	}

	NeuralModel* NeuralModelLoader::CreateFromJson(nlohmann::json& modelJson, const std::filesystem::path& extension, bool doPrewarm)
	{
		EnsureModelDefsAreLoaded();

		NeuralModelImpl* newModel = nullptr;

		if (extension == ".nam")
		{
			OversampleNAMConfig(modelJson, externalSampleRate);

			std::string arch = modelJson.at("architecture");

			if (arch == "SlimmableContainer")	// Packed A2 multi-model file 
			{
				ScalableCompositeModel* model = new ScalableCompositeModel;

				model->SetModelLoader(this);
				model->LoadFromJson(modelJson);

				newModel = model;
			}
			else if (arch == "Sequential")	// A chain of models, each loaded according to its own architecture
			{
				auto model = std::make_unique<SequentialModel>();

				model->SetModelLoader(this);
				model->LoadFromJson(modelJson);

				newModel = model.release();
			}
			else if (arch == "Linear")
			{
				auto model = std::make_unique<LinearModel>();

				model->SetModelLoader(this);
				model->LoadFromNAMJson(modelJson);

				newModel = model.release();
			}

			const bool isA2 = (newModel == nullptr) && NAMIsA2(modelJson.at("version"));

			if (newModel == nullptr)
			{
#ifdef BUILD_NAMCORE
				bool loadA2WithNAMCore = true;

#ifdef BUILD_STATIC_INTERNAL_NAMA2
				loadA2WithNAMCore = false;
#endif
				if ((wavenetLoadMode == EModelLoadMode::NAMCore) || (isA2 && (loadA2WithNAMCore || !NAMIsInternalA2(modelJson))))
				{
					NAMModel* model = new NAMModel;

					model->SetModelLoader(this);
					model->LoadFromJson(modelJson);

					newModel = model;
				}
#endif
			}

			auto& config = modelJson.at("config");

			if (newModel == nullptr)
			{
				if (arch == "WaveNet")
				{
					if (isA2 && !NAMIsInternalA2(modelJson))
						throw std::runtime_error("Model uses A2 features that are only supported by NAM Core");

					if (config.at("layers").size() == 1)
					{
#ifdef BUILD_STATIC_INTERNAL_NAMA2
						auto& layerConfig = config.at("layers").at(0);

						if (NAMIsA2Standard(modelJson))
						{
							const EActivationType activation = AllActivations(layerConfig.at("activation"), IsInternalTanh) ? EActivationType::Tanh : EActivationType::LeakyReLU;

							InternalModel* model = (layerConfig.at("channels") == 3) ? CreateStaticA2Model<3>(activation) : CreateStaticA2Model<8>(activation);

							model->SetModelLoader(this);
							model->LoadFromNAMJson(modelJson);

							newModel = model;
						}
#endif
					}
					else if ((config.at("layers").size() == 2) && !isA2)	// The static A1 models expect the A1 file format
					{
						auto& firstLayerConfig = config.at("layers").at(0);
						auto& secondLayerConfig = config.at("layers").at(1);

						if (!firstLayerConfig.at("gated") && !secondLayerConfig.at("gated") && !firstLayerConfig.at("head_bias") && secondLayerConfig.at("head_bias"))
						{
							bool isOfficialArchitecture = false;

							if (firstLayerConfig.at("channels") == 16)
							{
								if (CheckIntegerSequence(firstLayerConfig.at("dilations"), stdDilations) && CheckIntegerSequence(secondLayerConfig.at("dilations"), stdDilations))
								{
									isOfficialArchitecture = true;
								}
							}
							else
							{
								if (CheckIntegerSequence(firstLayerConfig.at("dilations"), liteDilations) && CheckIntegerSequence(secondLayerConfig.at("dilations"), liteDilations2))
								{
									isOfficialArchitecture = true;
								}
							}

							if (isOfficialArchitecture)
							{
								if (newModel == nullptr)
								{
									auto modelDef = FindInternalWaveNetDefinition(firstLayerConfig.at("channels"), firstLayerConfig.at("head_size"));

									if (modelDef != nullptr)
									{
										auto model = modelDef->CreateModel();

										model->SetModelLoader(this);
										model->LoadFromNAMJson(modelJson);

										newModel = model;
									}
								}
							}
						}
					}

					if (newModel == nullptr)
					{
						// Use a dynamic model if we had no static definition
						InternalWaveNetModelDyn* model = new InternalWaveNetModelDyn;

						model->SetModelLoader(this);

						if (model->LoadFromNAMJson(modelJson))
						{
							newModel = model;
						}
					}
				}
				else if (arch == "LSTM")
				{
#ifdef BUILD_STATIC_RTNEURAL
					if (lstmLoadMode == EModelLoadMode::RTNeural)
					{
						newModel = RTNeuralLoadNAMLSTM(modelJson, this);
					}
#endif

					if (newModel == nullptr)
					{
						auto modelDef = FindInternalLSTMDefinition(config.at("num_layers"), config.at("hidden_size"));

						if (modelDef != nullptr)
						{
							auto model = modelDef->CreateModel();

							model->SetModelLoader(this);
							model->LoadFromNAMJson(modelJson);

							newModel = model;
						}

						// Use a dynamic model if we had no static definition
						if (newModel == nullptr)
						{
							InternalLSTMModelDyn* model = new InternalLSTMModelDyn;

							model->SetModelLoader(this);

							if (model->LoadFromNAMJson(modelJson))
							{
								newModel = model;
							}
						}
					}
				}
			}
		}
		else if ((extension == ".json") || (extension == ".aidax"))
		{
			const auto layers = modelJson.at("layers");
			const size_t numLayers = layers.size() - 1;
			const std::string modelType = layers.at(0).at("type");
			const int hiddenSize = layers.at(0).at("shape").back();

			if (modelType == "lstm")
			{
#ifdef BUILD_STATIC_RTNEURAL
				if (lstmLoadMode == EModelLoadMode::RTNeural)
				{
					newModel = RTNeuralLoadKeras(modelJson, this);
				}
#endif

				if (newModel == nullptr && lstmLoadMode == EModelLoadMode::Internal)
				{
					if (numLayers == 1)
					{
						auto modelDef = FindInternalLSTMDefinition(numLayers, hiddenSize);

						if (modelDef != nullptr)
						{
							auto model = modelDef->CreateModel();

							if (model->LoadFromKerasJson(modelJson))
							{
								newModel = model;
							}
						}
					}

					if (newModel == nullptr)
					{
						// Use a dynamic model if we had no static definition
						InternalLSTMModelDyn* model = new InternalLSTMModelDyn;

						if (model->LoadFromKerasJson(modelJson))
						{
							newModel = model;
						}
					}
				}
			}
	
#ifdef BUILD_RTNEURAL
			if (newModel == nullptr)
			{
				// Use a dynamic model for other model types
				RTNeuralModelDyn* model = new RTNeuralModelDyn;
				model->LoadFromKerasJson(modelJson);

				newModel = model;
			}
#endif
		}

		if ((newModel != nullptr) && doPrewarm)
		{
			newModel->Prewarm();
		}

		return newModel;
	}
}