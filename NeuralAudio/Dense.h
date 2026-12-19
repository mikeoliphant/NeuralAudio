// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Based on WaveNet model structure from https://github.com/sdatkinson/NeuralAmpModelerCore
// with some template ideas from https://github.com/jatinchowdhury18/RTNeural-NAM

#include <vector>
#include "Conv1D.h"

namespace NeuralAudio
{
	template <typename T, int InChannels, int OutChannels, bool DoBias>
	class DenseLayerT
	{
	public:
		size_t GetNumWeights()
		{
			return weights.GetNumWeights();
		}

		void SetWeights(std::vector<float>::iterator& inWeights)
		{
			weights.SetWeights(inWeights);
		}

		void Process(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& output) const
		{
			weights.template Process<DoBias ? EOutputInit::Colwise : EOutputInit::Zero>(input, output);
		}

		// Adds to the output. Only for layers without a bias.
		void ProcessAcc(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& output) const
		{
			weights.template Process<EOutputInit::Accumulate>(input, output);
		}

	private:
		ConvolutionWeightsT<T, InChannels, OutChannels, 1, DoBias, 1> weights;
	};
}
