// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Based on WaveNet model structure from https://github.com/sdatkinson/NeuralAmpModelerCore
// with some template ideas from https://github.com/jatinchowdhury18/RTNeural-NAM

#include <vector>
#include "Conv1DDynamic.h"

namespace NeuralAudio
{
	class DenseLayer
	{
	private:
		ConvolutionWeights weights;

	public:
		DenseLayer(size_t inChannels, size_t outChannels, bool doBias) :
			weights(inChannels, outChannels, 1, doBias, 1)
		{
		}

		size_t GetNumWeights() const
		{
			return weights.GetNumWeights();
		}

		void SetWeights(std::vector<float>::iterator& inWeights)
		{
			weights.SetWeights(inWeights);
		}

		void Process(const DynamicSpan& input, const DynamicSpan& output) const
		{
			weights.Process<EOutputInit::Colwise>(input, output);
		}

		// Adds to the output. Only for layers without a bias.
		void ProcessAcc(const DynamicSpan& input, const DynamicSpan& output) const
		{
			weights.Process<EOutputInit::Accumulate>(input, output);
		}
	};
}
