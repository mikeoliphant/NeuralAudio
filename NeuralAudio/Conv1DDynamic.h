// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Based on WaveNet model structure from https://github.com/sdatkinson/NeuralAmpModelerCore
// with some template ideas from https://github.com/jatinchowdhury18/RTNeural-NAM

#include <algorithm>
#include <cassert>
#include <vector>
#include "ChannelBuffer.h"
#include "MatMul.h"

#ifndef WAVENET_MAX_NUM_FRAMES
#define WAVENET_MAX_NUM_FRAMES 64
#endif

#ifndef LAYER_ARRAY_BUFFER_PADDING
#define LAYER_ARRAY_BUFFER_PADDING 24
#endif

namespace NeuralAudio
{
	using DynamicBuffer = ChannelBufferAllocated<float>;
	using DynamicSpan = ChannelRowSpan<float, DynamicChannels>;

	// The weights of a convolution with any number of channels and any kernel size. ConvolutionWeightsT is the static version.
	class ConvolutionWeights
	{
	private:
		using Panels = ConvolutionPanels<8>;

		size_t inChannels;
		size_t outChannels;
		size_t kernelSize;
		bool doBias;
		size_t dilation;
		size_t paddedRows;
		DynamicBuffer panelWeights;		// For each panel: [kernel][in channel][panel width]
		DynamicBuffer panelBias;		// For each panel: [panel width]. Zero if there is no bias

		template <size_t NumRows, EOutputInit Init>
		void ProcessPanel(const float* input, float* output, const float* weights, const float* bias, const size_t numFrames) const
		{
			constexpr size_t width = Panels::GetPanelWidth(NumRows);

			const size_t kernelStride = inChannels * width;

			TiledConvolution<NumRows, width, Init>::template Process<DefaultTileFrames>(input, output,
				[weights, kernelStride](size_t k) { return weights + (k * kernelStride); }, bias, inChannels, outChannels, kernelSize, dilation, numFrames);
		}

		template <EOutputInit Init>
		void ProcessPanels(const float* input, float* output, const size_t numFrames) const
		{
			const float* weights = panelWeights.GetDataConst();
			const float* bias = panelBias.GetDataConst();

			for (size_t row = 0; row < outChannels; row += Panels::MaxPanelRows)
			{
				const size_t numRows = std::min(Panels::MaxPanelRows, outChannels - row);
				const size_t width = Panels::GetPanelWidth(numRows);

				switch (numRows)
				{
					case 1: ProcessPanel<1, Init>(input, output + row, weights, bias, numFrames); break;
					case 2: ProcessPanel<2, Init>(input, output + row, weights, bias, numFrames); break;
					case 3: ProcessPanel<3, Init>(input, output + row, weights, bias, numFrames); break;
					case 4: ProcessPanel<4, Init>(input, output + row, weights, bias, numFrames); break;
					case 5: ProcessPanel<5, Init>(input, output + row, weights, bias, numFrames); break;
					case 6: ProcessPanel<6, Init>(input, output + row, weights, bias, numFrames); break;
					case 7: ProcessPanel<7, Init>(input, output + row, weights, bias, numFrames); break;
					case 8: ProcessPanel<8, Init>(input, output + row, weights, bias, numFrames); break;
				}

				weights += kernelSize * inChannels * width;
				bias += width;
			}
		}

	public:
		ConvolutionWeights(size_t inChannels, size_t outChannels, size_t kernelSize, bool doBias, size_t dilation) :
			inChannels(inChannels),
			outChannels(outChannels),
			kernelSize(kernelSize),
			doBias(doBias),
			dilation(dilation),
			paddedRows(Panels::GetPaddedRows(outChannels)),
			panelWeights(1, paddedRows * inChannels * kernelSize),
			panelBias(1, paddedRows)
		{
		}

		size_t GetReceptiveFieldSize() const
		{
			return (kernelSize - 1) * dilation;
		}

		size_t GetNumWeights() const
		{
			return (outChannels * inChannels * kernelSize) + (doBias ? outChannels : 0);
		}

		void SetWeights(std::vector<float>::iterator& inWeights)
		{
			Panels::SetWeights(panelWeights.GetData(), inWeights, inChannels, outChannels, kernelSize);

			if (doBias)
			{
				for (size_t i = 0; i < outChannels; i++)
					panelBias(0, i) = *(inWeights++);
			}
		}

		// "input" must be preceded by GetReceptiveFieldSize() frames of history in its buffer
		template <EOutputInit Init>
		void Process(const DynamicSpan& input, const DynamicSpan& output) const
		{
			assert((input.GetNumChannels() == inChannels) && (output.GetNumChannels() == outChannels));
			assert(input.GetNumCols() == output.GetNumCols());
			assert((Init == EOutputInit::Colwise) || !doBias);

			ProcessPanels<Init>(input.GetDataConst(), output.GetData(), output.GetNumCols());
		}
	};

	class ChannelHistoryBuffer
	{
	private:
		size_t receptiveFieldSize;
		size_t bufferStart;
		DynamicBuffer buffer;

	public:
		ChannelHistoryBuffer(size_t channels, size_t receptiveFieldSize) :
			receptiveFieldSize(receptiveFieldSize),
			bufferStart(receptiveFieldSize),
			buffer(channels, receptiveFieldSize + ((LAYER_ARRAY_BUFFER_PADDING + 1) * WAVENET_MAX_NUM_FRAMES))
		{
		}

		void AllocBuffer(size_t allocNum)
		{
			buffer.SetZero();

			// offset prevents buffer rewinds of various layers from happening at the same time
#if (LAYER_ARRAY_BUFFER_PADDING == 0)
			(void)allocNum;

			bufferStart = receptiveFieldSize;
#else
			bufferStart = buffer.GetNumCols() - (WAVENET_MAX_NUM_FRAMES * ((allocNum % LAYER_ARRAY_BUFFER_PADDING) + 1));	// Do the modulo to handle cases where LAYER_ARRAY_BUFFER_PADDING is not big enough to handle offset
#endif
		}

		// The current frames. They are preceded by receptiveFieldSize frames of history.
		DynamicSpan GetCurrent(const size_t numFrames)
		{
			return buffer.Slice(bufferStart, numFrames);
		}

		void AdvanceFrames(const size_t numFrames)
		{
			bufferStart += numFrames;

			if ((bufferStart + WAVENET_MAX_NUM_FRAMES) > buffer.GetNumCols())
				RewindBuffer();
		}

		void RewindBuffer()
		{
			buffer.Slice(0, receptiveFieldSize).CopyData(buffer.Slice(bufferStart - receptiveFieldSize, receptiveFieldSize));

			bufferStart = receptiveFieldSize;
		}

		// Fill the history with the current frame
		void CopyBuffer()
		{
			auto slice = buffer.Slice(bufferStart, 1);

			for (size_t offset = 1; offset < receptiveFieldSize + 1; offset++)
			{
				buffer.Slice(bufferStart - offset, 1).CopyData(slice);
			}
		}
	};

	class Conv1D
	{
	private:
		ConvolutionWeights weights;
		ChannelHistoryBuffer channelBuffer;

	public:
		Conv1D(size_t inChannels, size_t outChannels, size_t kernelSize, bool doBias, size_t dilation) :
			weights(inChannels, outChannels, kernelSize, doBias, dilation),
			channelBuffer(inChannels, weights.GetReceptiveFieldSize())
		{
		}

		size_t GetReceptiveFieldSize() const
		{
			return weights.GetReceptiveFieldSize();
		}

		size_t GetNumWeights() const
		{
			return weights.GetNumWeights();
		}

		void SetWeights(std::vector<float>::iterator& inWeights)
		{
			weights.SetWeights(inWeights);
		}

		ChannelHistoryBuffer& GetChannelBuffer()
		{
			return channelBuffer;
		}

		DynamicSpan GetInputBuffer(const size_t numFrames)
		{
			return channelBuffer.GetCurrent(numFrames);
		}

		void Process(const DynamicSpan& output)
		{
			weights.Process<EOutputInit::Colwise>(GetInputBuffer(output.GetNumCols()), output);
		}
	};
}
