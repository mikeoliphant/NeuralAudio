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
	template <typename T, int Channels, int ReceptiveFieldSize>
	class ChannelHistoryBufferT
	{
	public:
		static constexpr auto BufferSize = (ReceptiveFieldSize == 0) ? WAVENET_MAX_NUM_FRAMES : ReceptiveFieldSize + ((LAYER_ARRAY_BUFFER_PADDING + 1) * WAVENET_MAX_NUM_FRAMES);

		ChannelBuffer<T, Channels, BufferSize> buffer;
		size_t bufferStart;

		void AllocBuffer(int allocNum)
		{
			buffer.SetZero();

			//if (offset > (size - (ReceptiveFieldSize + WAVENET_MAX_NUM_FRAMES)))
			//{
			//	bufferStart = ReceptiveFieldSize;
			//}
			//else
			//{
			//	bufferStart = size - offset;
			//}

#if (LAYER_ARRAY_BUFFER_PADDING == 0)
			bufferStart = ReceptiveFieldSize;
#else
			if constexpr (ReceptiveFieldSize == 0)
				bufferStart = 0;
			else
				bufferStart = BufferSize - (WAVENET_MAX_NUM_FRAMES * ((allocNum % LAYER_ARRAY_BUFFER_PADDING) + 1));	// Do the modulo to handle cases where LAYER_ARRAY_BUFFER_PADDING is not big enough to handle offset
#endif
		}

		void AdvanceFrames(const size_t numFrames)
		{
			if constexpr (ReceptiveFieldSize > 0)
			{
				bufferStart += numFrames;

				if ((bufferStart + WAVENET_MAX_NUM_FRAMES) > (size_t)buffer.GetNumCols())
					RewindBuffer();
			}
		}

		void RewindBuffer()
		{
			buffer.Slice(0, ReceptiveFieldSize).CopyData(buffer.Slice(bufferStart - ReceptiveFieldSize, ReceptiveFieldSize));

			bufferStart = ReceptiveFieldSize;
		}

		void CopyBuffer()
		{
			auto slice = buffer.Slice(bufferStart, 1);

			for (size_t offset = 1; offset < ReceptiveFieldSize + 1; offset++)
			{
				buffer.Slice(bufferStart - offset, 1).CopyData(slice);
			}
		}
	};

	// The weights of a convolution (or a dense layer, if the kernel size is 1). ConvolutionWeights is the dynamic version.
	template <typename T, int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
	class ConvolutionWeightsT
	{
	private:
		// 16 channels use one wide panel, with half the frames so that the accumulators still fit in the registers. Compared to
		// two panels of 8, this is much faster with Clang and slightly slower with MSVC.
		static constexpr size_t MaxPanelRows = ((OutChannels % 16) == 0) ? 16 : 8;
		static constexpr size_t TileFrames = (MaxPanelRows == 16) ? (DefaultTileFrames / 2) : DefaultTileFrames;

		using Panels = ConvolutionPanels<MaxPanelRows>;

		static constexpr size_t PaddedRows = Panels::GetPaddedRows(OutChannels);

		ChannelBuffer<T, 1, PaddedRows * InChannels * KernelSize> panelWeights;		// For each panel: [kernel][in channel][panel width]
		ChannelBuffer<T, 1, PaddedRows> panelBias;		// For each panel: [panel width]. Zero if there is no bias

		template <EOutputInit Init, size_t Row = 0>
		inline void ProcessPanels(const T* input, T* output, const size_t numFrames) const
		{
			constexpr size_t NumRows = std::min(MaxPanelRows, OutChannels - Row);
			constexpr size_t Width = Panels::GetPanelWidth(NumRows);

			const T* weights = panelWeights.GetDataConst(Row * InChannels * KernelSize);

			TiledConvolution<NumRows, Width, Init>::template Process<TileFrames>(input, output + Row,
				[weights](size_t k) { return weights + (k * InChannels * Width); }, panelBias.GetDataConst(Row),
				ConstSize<InChannels>{}, ConstSize<OutChannels>{}, ConstSize<KernelSize>{}, Dilation, numFrames);

			if constexpr ((Row + NumRows) < OutChannels)
				ProcessPanels<Init, Row + NumRows>(input, output, numFrames);
		}

	public:
		ConvolutionWeightsT()
		{
			// The padding has to be zero, and so does the bias if it isn't used
			panelWeights.SetZero();
			panelBias.SetZero();
		}

		static constexpr size_t GetNumWeights()
		{
			return (OutChannels * InChannels * KernelSize) + (DoBias ? OutChannels : 0);
		}

		void SetWeights(std::vector<float>::iterator& inWeights)
		{
			Panels::SetWeights(panelWeights.GetData(), inWeights, InChannels, OutChannels, KernelSize);

			if constexpr (DoBias)
			{
				for (size_t i = 0; i < OutChannels; i++)
					panelBias(0, i) = *(inWeights++);
			}
		}

		// "input" must be preceded by (KernelSize - 1) * Dilation frames of history in its buffer
		template <EOutputInit Init>
		inline void Process(const ChannelRowSpan<T, InChannels>& input, const ChannelRowSpan<T, OutChannels>& output) const
		{
			static_assert((Init == EOutputInit::Colwise) || !DoBias, "The bias is only applied with EOutputInit::Colwise");

			assert(input.GetNumCols() == output.GetNumCols());

			ProcessPanels<Init>(input.GetDataConst(), output.GetData(), output.GetNumCols());
		}
	};

	template <typename T, int InChannels, int OutChannels, int KernelSize, bool DoBias, int Dilation>
	class Conv1DT
	{
	public:
		static constexpr auto ReceptiveFieldSize = (KernelSize - 1) * Dilation;
		ChannelHistoryBufferT<T, InChannels, ReceptiveFieldSize> channelBuffer;

		size_t GetNumWeights()
		{
			return weights.GetNumWeights();
		}

		void SetWeights(std::vector<float>::iterator& inWeights)
		{
			weights.SetWeights(inWeights);
		}

		auto GetInputBuffer(size_t numFrames)
		{
			return channelBuffer.buffer.Slice(channelBuffer.bufferStart, numFrames);
		}

		inline void Process(const ChannelRowSpan<T, OutChannels>& output)
		{
			weights.template Process<DoBias ? EOutputInit::Colwise : EOutputInit::Zero>(GetInputBuffer(output.GetNumCols()), output);
		}

	private:
		ConvolutionWeightsT<T, InChannels, OutChannels, KernelSize, DoBias, Dilation> weights;
	};
}
