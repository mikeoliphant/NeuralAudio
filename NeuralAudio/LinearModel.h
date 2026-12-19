// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <stdexcept>
#include <vector>
#include "AudioDsp/Convolution.h"
#include "InternalModel.h"

namespace NeuralAudio
{
	// A convolution with an impulse response, plus an optional bias (NAM's "Linear" architecture). Mono only.
	class LinearModel : public InternalModel
	{
		public:
			bool IsStatic() override
			{
				return true;	// There is no faster version
			}

			bool CreateModelFromNAMJson(const nlohmann::json& modelJson) override
			{
				const auto& config = modelJson.at("config");

				if ((config.value("in_channels", 1) != 1) || (config.value("out_channels", 1) != 1))
					throw std::runtime_error("Linear model must have one input and one output channel");

				const int numTaps = config.at("receptive_field");
				const bool hasBias = config.at("bias");
				const int dilation = config.value("dilation", 1);	// Not part of the file format: it is set for oversampling

				if ((numTaps < 1) || (dilation < 1))
					throw std::runtime_error("Linear model has an invalid size");

				const std::vector<float> weights = modelJson.at("weights");

				if (weights.size() != ((size_t)numTaps + (hasBias ? 1 : 0)))
					throw std::runtime_error("Wrong number of weights for Linear model");

				// The weights start with the tap for the current sample
				std::vector<float> impulse((((size_t)numTaps - 1) * dilation) + 1, 0.0f);

				for (size_t i = 0; i < (size_t)numTaps; i++)
					impulse[i * dilation] = weights[i];

				bias = hasBias ? weights.back() : 0.0f;
				receptiveFieldSize = (int)impulse.size() - 1;

				convolver.SetImpulse(impulse);

				return true;
			}

			int GetReceptiveFieldSize() override
			{
				return receptiveFieldSize;
			}

			void Process(const float* input, float* output, size_t numSamples) override
			{
				convolver.Process({ input, numSamples }, { output, numSamples });

				if (bias != 0.0f)
				{
					for (size_t i = 0; i < numSamples; i++)
						output[i] += bias;
				}
			}

			void Prewarm() override
			{
				convolver.Reset();
			}

		private:
			AudioDsp::Convolver<float> convolver;
			float bias = 0.0f;
			int receptiveFieldSize = 0;
	};
}
