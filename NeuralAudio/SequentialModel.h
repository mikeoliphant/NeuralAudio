// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>
#include "NeuralModel.h"
#include "NeuralModelImpl.h"

namespace NeuralAudio
{
	// A chain of models, where each one processes the output of the one before it (NAM's "Sequential" architecture)
	class SequentialModel : public NeuralModelImpl
	{
		public:
			bool LoadFromJson(nlohmann::json& modelJson)
			{
				ReadNAMConfig(modelJson);

				return CreateModelFromNAMJson(modelJson);
			}

			virtual bool CreateModelFromNAMJson(nlohmann::json& modelJson)
			{
				// Each model has its own weights
				if (modelJson.contains("weights") && !modelJson.at("weights").empty())
					throw std::runtime_error("Sequential model must not have weights of its own");

				auto& modelsJson = modelJson.at("config").at("models");

				if (!modelsJson.is_array() || modelsJson.empty())
					throw std::runtime_error("Sequential model has no models");

				for (auto& childJson : modelsJson)
				{
					std::unique_ptr<NeuralModel> child(loader->CreateFromJson(childJson, ".nam", false));

					auto* childImpl = dynamic_cast<NeuralModelImpl*>(child.get());

					if (childImpl == nullptr)
						throw std::runtime_error("Sequential model contains an unsupported model");

					child.release();
					models.emplace_back(childImpl);
				}

				return true;
			}

			// NAM Core if any of the models use it
			EModelLoadMode GetLoadMode() override
			{
				for (auto& model : models)
				{
					if (model->GetLoadMode() != EModelLoadMode::Internal)
						return model->GetLoadMode();
				}

				return EModelLoadMode::Internal;
			}

			bool IsStatic() override
			{
				return std::all_of(models.begin(), models.end(), [](const auto& model) { return model->IsStatic(); });
			}

			bool HasQualityScaling() override
			{
				return std::any_of(models.begin(), models.end(), [](const auto& model) { return model->HasQualityScaling(); });
			}

			float GetQualityScaleFactor() override
			{
				for (auto& model : models)
				{
					if (model->HasQualityScaling())
						return model->GetQualityScaleFactor();
				}

				return NeuralModelImpl::GetQualityScaleFactor();
			}

			bool IsQualityChangeRealtimeSafe(float newScaleFactor) override
			{
				return std::all_of(models.begin(), models.end(), [newScaleFactor](const auto& model) { return model->IsQualityChangeRealtimeSafe(newScaleFactor); });
			}

			void SetQualityScaleFactor(float scaleFactor) override
			{
				for (auto& model : models)
				{
					model->SetQualityScaleFactor(scaleFactor);
				}
			}

			int GetReceptiveFieldSize() override
			{
				int receptiveFieldSize = 0;

				for (auto& model : models)
				{
					const int modelSize = model->GetReceptiveFieldSize();

					if (modelSize < 0)
						return -1;	// No fixed size

					receptiveFieldSize += modelSize;
				}

				return receptiveFieldSize;
			}

			void SetMaxAudioBufferSize(const int maxSize) override
			{
				for (auto& model : models)
				{
					model->SetMaxAudioBufferSize(maxSize);
				}
			}

			void Process(const float* input, float* output, size_t numSamples) override
			{
				models[0]->Process(input, output, numSamples);

				// The rest work in place, which every model type supports
				for (size_t i = 1; i < models.size(); i++)
				{
					models[i]->Process(output, output, numSamples);
				}
			}

			void Prewarm() override
			{
				for (auto& model : models)
				{
					model->Prewarm();
				}

				// That settles each model for silence, but a model's output for silence isn't always zero. Run silence through the
				// whole chain, for long enough that the later models settle for what they actually get.
				size_t numSamples = 0;

				for (size_t i = 1; i < models.size(); i++)
				{
					const int modelSize = models[i]->GetReceptiveFieldSize();

					numSamples += (modelSize < 0) ? UnknownReceptiveFieldSize : (size_t)modelSize;
				}

				const size_t numBlocks = (numSamples + PrewarmBlockSize - 1) / PrewarmBlockSize;

				NeuralModelImpl::Prewarm(numBlocks * PrewarmBlockSize, PrewarmBlockSize);
			}

		private:
			static constexpr size_t PrewarmBlockSize = 64;
			static constexpr size_t UnknownReceptiveFieldSize = 2048;	// The same as LSTM models use to prewarm

			std::vector<std::unique_ptr<NeuralModelImpl>> models;
	};
}
