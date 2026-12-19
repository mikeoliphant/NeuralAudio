// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <type_traits>
#include <vector>
#include <Eigen/Core>

namespace NeuralAudio
{
	// How the output of a multiplication starts out
	enum class EOutputInit
	{
		Zero,
		Colwise,		// Every frame starts with the same values (ie: a bias)
		Accumulate		// Add to the existing output
	};

	// The sizes for TiledConvolution can be constants (so the compiler can optimize for them), or a normal size_t
	template <size_t Value>
	using ConstSize = std::integral_constant<size_t, Value>;

	// A dilated convolution (or a matrix multiplication, if the kernel size is 1) that calculates several frames at once, so
	// that the accumulators can stay in registers. Based on @jfsantos NAM Core implementation -
	// https://github.com/sdatkinson/NeuralAmpModelerCore/pull/277
	//
	// It calculates NumRows output channels. PanelWidth is the number of weights for each input channel, which can include
	// padding to get to a SIMD-friendly width.
	template <size_t NumRows, size_t PanelWidth, EOutputInit Init>
	struct TiledConvolution
	{
		// getWeights(k) gives the weights for a kernel position: [in channel][PanelWidth]. initData also has PanelWidth values.
		template <size_t TileFrames, typename T, typename GetWeights, typename InSize, typename OutSize, typename KernelSize>
		static inline void Process(const T* input, T* output, const GetWeights& getWeights, const T* initData,
			InSize inChannels, OutSize outChannels, KernelSize kernelSize, size_t dilation, size_t numFrames)
		{
			size_t frame = 0;

			for (; (frame + TileFrames) <= numFrames; frame += TileFrames)
				ProcessTile<TileFrames>(input + (frame * inChannels), output + (frame * outChannels), getWeights, initData, inChannels, outChannels, kernelSize, dilation);

			for (; frame < numFrames; frame++)
				ProcessTile<1>(input + (frame * inChannels), output + (frame * outChannels), getWeights, initData, inChannels, outChannels, kernelSize, dilation);
		}

	private:
		template <size_t NumFrames, typename T, typename GetWeights, typename InSize, typename OutSize, typename KernelSize>
		static inline void ProcessTile(const T* __restrict input, T* __restrict output, const GetWeights& getWeights, const T* __restrict initData,
			InSize inChannels, OutSize outChannels, KernelSize kernelSize, size_t dilation)
		{
			// Explicit SIMD rather than plain loops: compilers drop the unused padding from a loop, which stops it being vectorized
			using BestPacket = typename Eigen::internal::find_best_packet<T, (int)PanelWidth>::type;

			// The smallest packet can be wider than a narrow panel. Eigen's packet functions also work on single values.
			using Packet = std::conditional_t<(Eigen::internal::unpacket_traits<BestPacket>::size <= PanelWidth), BestPacket, T>;

			constexpr size_t PacketSize = Eigen::internal::unpacket_traits<Packet>::size;
			constexpr size_t NumPackets = PanelWidth / PacketSize;
			constexpr bool IsPadded = (NumRows != PanelWidth);

			static_assert((NumPackets * PacketSize) == PanelWidth, "Panel width must be a multiple of the packet size");

			Packet acc[NumFrames][NumPackets];

			for (size_t f = 0; f < NumFrames; f++)
			{
				for (size_t p = 0; p < NumPackets; p++)
				{
					if constexpr (Init == EOutputInit::Colwise)
						acc[f][p] = Eigen::internal::ploadu<Packet>(initData + (p * PacketSize));
					else if constexpr ((Init == EOutputInit::Accumulate) && !IsPadded)
						acc[f][p] = Eigen::internal::ploadu<Packet>(output + (f * outChannels) + (p * PacketSize));
					else
						acc[f][p] = Eigen::internal::pset1<Packet>(T(0));
				}
			}

			for (size_t k = 0; k < kernelSize; k++)
			{
				const T* __restrict in = input - ((kernelSize - 1 - k) * dilation * inChannels);
				const T* __restrict weights = getWeights(k);

				for (size_t c = 0; c < inChannels; c++)
				{
					Packet w[NumPackets];

					for (size_t p = 0; p < NumPackets; p++)
						w[p] = Eigen::internal::ploadu<Packet>(weights + (p * PacketSize));

					for (size_t f = 0; f < NumFrames; f++)
					{
						const Packet value = Eigen::internal::pset1<Packet>(in[(f * inChannels) + c]);

						for (size_t p = 0; p < NumPackets; p++)
							acc[f][p] = Eigen::internal::pmadd(w[p], value, acc[f][p]);
					}

					weights += PanelWidth;
				}
			}

			for (size_t f = 0; f < NumFrames; f++)
			{
				T* __restrict out = output + (f * outChannels);

				if constexpr (!IsPadded)
				{
					for (size_t p = 0; p < NumPackets; p++)
						Eigen::internal::pstoreu(out + (p * PacketSize), acc[f][p]);
				}
				else
				{
					T values[PanelWidth];

					for (size_t p = 0; p < NumPackets; p++)
						Eigen::internal::pstoreu(values + (p * PacketSize), acc[f][p]);

					for (size_t r = 0; r < NumRows; r++)
					{
						if constexpr (Init == EOutputInit::Accumulate)
							out[r] += values[r];
						else
							out[r] = values[r];
					}
				}
			}
		}
	};

#if defined(MULTIFRAME_8X8_CONVOLUTION) && (MULTIFRAME_8X8_CONVOLUTION > 0)
	static constexpr size_t DefaultTileFrames = MULTIFRAME_8X8_CONVOLUTION;
#elif defined(EIGEN_VECTORIZE_AVX)
	static constexpr size_t DefaultTileFrames = 8;	// With fewer, the latency of the multiply-adds limits the speed
#else
	static constexpr size_t DefaultTileFrames = 4;
#endif

	// How the weights of a convolution are stored for TiledConvolution.
	//
	// The output channels are split into panels of up to MaxRows rows. Each panel's weights are stored contiguously, zero-padded
	// to a SIMD-friendly width: [kernel][in channel][panel width].
	template <size_t MaxRows>
	struct ConvolutionPanels
	{
		static constexpr size_t MaxPanelRows = MaxRows;

		static constexpr size_t GetPanelWidth(size_t numRows)
		{
			size_t width = 1;

			while (width < numRows)
				width *= 2;

			return width;
		}

		static constexpr size_t GetPaddedRows(size_t numRows)
		{
			const size_t lastPanelRows = numRows % MaxRows;

			return (numRows - lastPanelRows) + ((lastPanelRows > 0) ? GetPanelWidth(lastPanelRows) : 0);
		}

		// Read weights in model file order: [out channel][in channel][kernel]
		template <typename T>
		static void SetWeights(T* panelWeights, std::vector<float>::iterator& inWeights, size_t inChannels, size_t outChannels, size_t kernelSize)
		{
			// All panels before the last one have MaxRows rows, so a panel's offset only depends on its first row
			for (size_t i = 0; i < outChannels; i++)
			{
				const size_t panelRow = i % MaxRows;
				const size_t panelStart = i - panelRow;
				const size_t width = GetPanelWidth(std::min(MaxRows, outChannels - panelStart));

				T* weights = panelWeights + (panelStart * inChannels * kernelSize);

				for (size_t j = 0; j < inChannels; j++)
					for (size_t k = 0; k < kernelSize; k++)
						weights[(((k * inChannels) + j) * width) + panelRow] = *(inWeights++);
			}
		}
	};

	template <typename T, int InChannels, int OutChannels>
	struct MatMul
	{
		#define IsKernel(In, Out) ((InChannels == In) && (OutChannels == Out))

		static constexpr bool HasKernel() { return (IsKernel(3, 3) || IsKernel(8, 1) || IsKernel(3, 1) || IsKernel(1, 3) || IsKernel(8, 8) || IsKernel(1, 8)); }

		static inline void MultiplyInitZero(const T* inData, T* outData, const T* weights, size_t numFrames)
		{
			Multiply<EOutputInit::Zero>(inData, outData, weights, nullptr, numFrames);
		}

		static inline void MultiplyInitColwise(const T* inData, T* outData, const T* weights, const T* initData, size_t numFrames)
		{
			Multiply<EOutputInit::Colwise>(inData, outData, weights, initData, numFrames);
		}

		static inline void MultiplyAccumlulate(const T* inData, T* outData, const T* weights, size_t numFrames)
		{
			Multiply<EOutputInit::Accumulate>(inData, outData, weights, nullptr, numFrames);
		}

	private:
		// The starting value for an output channel
		template <EOutputInit Init>
		static inline T GetInit(const T* initData, const T* out, size_t channel)
		{
			if constexpr (Init == EOutputInit::Colwise)
				return initData[channel];
			else if constexpr (Init == EOutputInit::Accumulate)
				return out[channel];
			else
				return T(0);
		}

		template <EOutputInit Init>
		static inline void Multiply(const T* inData, T* outData, const T* weights, const T* initData, size_t numFrames)
		{
			static_assert(HasKernel(), "Multiplication not implemented for InChannel/OutChannel combination");

			if constexpr (OutChannels == 8)
			{
				TiledConvolution<8, 8, Init>::template Process<DefaultTileFrames>(inData, outData, [weights](size_t) { return weights; }, initData,
					ConstSize<InChannels>{}, ConstSize<8>{}, ConstSize<1>{}, 1, numFrames);
			}
			else if constexpr (IsKernel(3, 3))	// Inspired by @jfsantos NAM Core a2fast - https://github.com/sdatkinson/NeuralAmpModelerCore/blob/main/NAM/wavenet/a2_fast.cpp
			{
				const T w00 = weights[0], w10 = weights[1], w20 = weights[2];
				const T w01 = weights[3], w11 = weights[4], w21 = weights[5];
				const T w02 = weights[6], w12 = weights[7], w22 = weights[8];

				for (size_t frame = 0; frame < numFrames; frame++)
				{
					const size_t offset = frame * 3;
					const T* in = &inData[offset];
					T* out = &outData[offset];

					T a0 = GetInit<Init>(initData, out, 0) + w00 * in[0];
					T a1 = GetInit<Init>(initData, out, 1) + w10 * in[0];
					T a2 = GetInit<Init>(initData, out, 2) + w20 * in[0];
					a0 += w01 * in[1];
					a1 += w11 * in[1];
					a2 += w21 * in[1];
					a0 += w02 * in[2];
					a1 += w12 * in[2];
					a2 += w22 * in[2];
					out[0] = a0;
					out[1] = a1;
					out[2] = a2;
				}		
			}
			else if constexpr (IsKernel(8, 1))
			{
				const T w0 = weights[0], w1 = weights[1], w2 = weights[2], w3 = weights[3];
				const T w4 = weights[4], w5 = weights[5], w6 = weights[6], w7 = weights[7];

				for (size_t frame = 0; frame < numFrames; frame++)
				{
					const size_t offset = frame * InChannels;
					const T* in = &inData[offset];

					T a0 = GetInit<Init>(initData, &outData[frame], 0) + w0 * in[0];
					a0 += w1 * in[1];
					a0 += w2 * in[2];
					a0 += w3 * in[3];
					a0 += w4 * in[4];
					a0 += w5 * in[5];
					a0 += w6 * in[6];
					a0 += w7 * in[7];
					outData[frame] = a0;
				}
			}
			else if constexpr (IsKernel(3, 1))
			{
				const T w0 = weights[0], w1 = weights[1], w2 = weights[2];

				for (size_t frame = 0; frame < numFrames; frame++)
				{
					const size_t offset = frame * 3;
					const T* in = &inData[offset];

					T a0 = GetInit<Init>(initData, &outData[frame], 0) + w0 * in[0];
					a0 += w1 * in[1];
					a0 += w2 * in[2];
					outData[frame] = a0;
				}
			}
			else if constexpr (IsKernel(1, 3))
			{
				const T w0 = weights[0], w1 = weights[1], w2 = weights[2];

				for (size_t frame = 0; frame < numFrames; frame++)
				{
					const size_t offset = frame * 3;
					T* out = &outData[offset];

					const T in = inData[frame];

					out[0] = GetInit<Init>(initData, out, 0) + (w0 * in);
					out[1] = GetInit<Init>(initData, out, 1) + (w1 * in);
					out[2] = GetInit<Init>(initData, out, 2) + (w2 * in);
				}
			}
		}
	};
}
