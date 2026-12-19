// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Based on WaveNet model structure from https://github.com/sdatkinson/NeuralAmpModelerCore
// with some template ideas from https://github.com/jatinchowdhury18/RTNeural-NAM

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include "TemplateHelper.h"
#include "Activation.h"
#include "ChannelBuffer.h"
#include "Conv1D.h"
#include "Dense.h"

namespace NeuralAudio
{
	template <typename T, int ConditionSize, int Channels, int KernelSize, int Dilation, EActivationType Activation>
	class WaveNetLayerT
	{
	private:
		Conv1DT<T, Channels, Channels, KernelSize, true, Dilation> conv1D;
		DenseLayerT<T, ConditionSize, Channels, false> inputMixin;
		DenseLayerT<T, Channels, Channels, true> oneByOne;

	public:
		static constexpr auto ReceptiveFieldSize = (KernelSize - 1) * Dilation;
		static constexpr auto KernelSizeP = KernelSize;
		static constexpr auto DilationP = Dilation;

		WaveNetLayerT()
		{
		}

		void AllocBuffer(int allocNum)
		{
			conv1D.channelBuffer.AllocBuffer(allocNum);
		}

		size_t GetNumWeights()
		{
			return conv1D.GetNumWeights() + inputMixin.GetNumWeights() + oneByOne.GetNumWeights();
		}

		void SetWeights(std::vector<float>::iterator& weights)
		{
			conv1D.SetWeights(weights);
			inputMixin.SetWeights(weights);
			oneByOne.SetWeights(weights);
		}

		Conv1DT<T, Channels, Channels, KernelSize, true, Dilation>& GetConv1D()
		{
			return conv1D;
		}

		DenseLayerT<T, ConditionSize, Channels, false>& GetInputMixin()
		{
			return inputMixin;
		}

		DenseLayerT<T, Channels, Channels, true>& GetOneByOne()
		{
			return oneByOne;
		}

		void AdvanceFrames(const size_t numFrames)
		{
			conv1D.channelBuffer.AdvanceFrames(numFrames);
		}

		auto GetInputBuffer(size_t numFrames)
		{
			return conv1D.channelBuffer.buffer.Slice(conv1D.channelBuffer.bufferStart, numFrames);
		}

		void CopyBuffer()
		{
			conv1D.channelBuffer.CopyBuffer();
		}

		template <bool NeedOutput = true>
		void Process(const ChannelRowSpan<T, ConditionSize>& condition, const ChannelRowSpan<T, Channels>& headInput, const ChannelRowSpan<T, Channels>& output)
		{
			ChannelBuffer<T, Channels, WAVENET_MAX_NUM_FRAMES> state;

			size_t numFrames = output.GetNumCols();

			auto block = state.Slice(numFrames);

			conv1D.Process(block);

			inputMixin.ProcessAcc(condition, block);

			if constexpr (Activation == EActivationType::Tanh)
			{
				WAVENET_MATH<T>::template Tanh<Channels>(block);
			}
			else if constexpr (Activation == EActivationType::LeakyReLU)
			{
				WAVENET_MATH<T>::template LeakyReLU<Channels>(block);
			}

			headInput.AddData(block);

			if constexpr (NeedOutput)
			{
				oneByOne.Process(block, output);

				output.AddData(conv1D.GetInputBuffer(numFrames));
			}
		}
	};

	template <int... values>
		using Dilations = std::integer_sequence<int, values...>;

	template <int... values>
		using KernelSizes = std::integer_sequence<int, values...>;

	template <typename T, int InputSize, int ConditionSize, int HeadSize, int HeadKernelSize, int HeadDilation, int Channels, typename KernelSizeSequence, typename DilationsSequence, bool HasHeadBias, EActivationType Activation>
	class WaveNetLayerArrayT
	{
		template <typename, typename>
		struct LayersHelper
		{
		};

		template <int... dilationVals, int... kernelSizeVals>
		struct LayersHelper<KernelSizes<kernelSizeVals...>, Dilations<dilationVals...>>
		{
			using type = std::tuple<WaveNetLayerT<T, ConditionSize, Channels, kernelSizeVals, dilationVals, Activation>...>;
		};

		using Layers = typename LayersHelper<KernelSizeSequence, DilationsSequence>::type;

	private:
		Layers layers;
		DenseLayerT<T, InputSize, Channels, false> rechannel;
		Conv1DT<T, Channels, HeadSize, HeadKernelSize, HasHeadBias, HeadDilation> headRechannel;

	public:
		static constexpr auto NumChannelsP = Channels;
		static constexpr auto HeadSizeP = HeadSize;
		static constexpr auto NumLayers = std::tuple_size_v<decltype (layers)>;
		static constexpr auto LastLayer = NumLayers - 1;

		ChannelBuffer<T, Channels, WAVENET_MAX_NUM_FRAMES> arrayOutputs;
		ChannelBuffer<T, HeadSize, WAVENET_MAX_NUM_FRAMES> headOutputs;
		int ReceptiveFieldSize = 0;	// This should be a static constexpr, but I haven't sorted out the right template magic

		WaveNetLayerArrayT()
		{
			ForEachIndex<NumLayers>([&](auto layerIndex)
				{
					ReceptiveFieldSize += std::get<layerIndex>(layers).ReceptiveFieldSize;
				});

			ReceptiveFieldSize += headRechannel.ReceptiveFieldSize;
		}

		int AllocBuffers(int allocNum)
		{
			ForEachIndex<NumLayers>([&](auto layerIndex)
				{
					std::get<layerIndex>(layers).AllocBuffer(allocNum++);
				});

			headRechannel.channelBuffer.AllocBuffer(allocNum++);

			return allocNum;
		}

		size_t GetNumWeights()
		{
			size_t numWeights = rechannel.GetNumWeights();

			ForEachIndex<NumLayers>([&](auto layerIndex)
				{
					numWeights += std::get<layerIndex>(layers).GetNumWeights();
				});

			numWeights += headRechannel.GetNumWeights();

			return numWeights;
		}

		void SetWeights(std::vector<float>::iterator& weights)
		{
			rechannel.SetWeights(weights);

			ForEachIndex<NumLayers>([&](auto layerIndex)
				{
					std::get<layerIndex>(layers).SetWeights(weights);
				});

			headRechannel.SetWeights(weights);
		}

		Layers& GetLayers()
		{
			return layers;
		}

		DenseLayerT<T, InputSize, Channels, false>& GetRechannel()
		{
			return rechannel;
		}

		Conv1DT<T, Channels, HeadSize, HeadKernelSize, HasHeadBias, HeadDilation>& GetHeadRechannel()
		{
			return headRechannel;
		}

		void Prewarm(const ChannelRowSpan<T, InputSize>& layerInputs, const ChannelRowSpan<T, ConditionSize>& condition, const ChannelRowSpan<T, Channels>& headInputs)
		{
			rechannel.Process(layerInputs, std::get<0>(layers).GetInputBuffer(1));

			ForEachIndex<NumLayers>([&](auto layerIndex)
				{
					std::get<layerIndex>(layers).CopyBuffer();

					if constexpr (layerIndex == LastLayer)
					{
						std::get<layerIndex>(layers).Process(condition, headInputs, arrayOutputs.Slice(1));
					}
					else
					{
						std::get<layerIndex>(layers).Process(condition, headInputs, std::get<layerIndex + 1>(layers).GetInputBuffer(1));
					}
				});

			//headRechannel.channelBuffer.buffer.middleCols(headRechannel.channelBuffer.bufferStart, 1).noalias() = headInputs.leftCols(1);	// Should be able to avoid this copy

			headRechannel.GetInputBuffer(1).CopyData(headInputs.Slice(1));
			headRechannel.channelBuffer.CopyBuffer();
			headRechannel.Process(headOutputs.Slice(1));
		}

		template <bool NeedOutput = true>
		void Process(const ChannelRowSpan<T, InputSize>& layerInputs, const ChannelRowSpan<T, ConditionSize>& condition, const ChannelRowSpan<T, Channels>& headInputs)
		{
			size_t numFrames = condition.GetNumCols();

			rechannel.Process(layerInputs, std::get<0>(layers).GetInputBuffer(numFrames));

			ForEachIndex<NumLayers>([&](auto layerIndex)
				{
					if constexpr (layerIndex == LastLayer)
					{
						std::get<layerIndex>(layers).template Process<NeedOutput>(condition, headInputs, arrayOutputs.Slice(numFrames));
					}
					else
					{
						std::get<layerIndex>(layers).Process(condition, headInputs,	std::get<layerIndex + 1>(layers).GetInputBuffer(numFrames));
					}

					std::get<layerIndex>(layers).AdvanceFrames(numFrames);
				});


			//headRechannel.channelBuffer.buffer.middleCols(headRechannel.channelBuffer.bufferStart, numFrames).noalias() = headInputs.leftCols(numFrames);	// Should be able to avoid this copy

			headRechannel.GetInputBuffer(numFrames).CopyData(headInputs);
			headRechannel.Process(headOutputs.Slice(numFrames));
			headRechannel.channelBuffer.AdvanceFrames(numFrames);
		}
	};

	template <typename T, typename... LayerArrays>
	class WaveNetModelT
	{
	public:
		int ReceptiveFieldSize = 0;	// This should be a static constexpr, but I haven't sorted out the right template magic

		static constexpr auto headLayerChannels = std::tuple_element_t<0, std::tuple<LayerArrays...>>::NumChannelsP;
		static constexpr auto NumLayerArrays = std::tuple_size_v<std::tuple<LayerArrays...>>;
		static constexpr auto LastLayerArray = NumLayerArrays - 1;

		WaveNetModelT()
		{
			int allocNum = 0;

			ForEachIndex<sizeof...(LayerArrays)>([&](auto layerIndex)
				{
					ReceptiveFieldSize += std::get<layerIndex>(layerArrays).ReceptiveFieldSize;

					allocNum = std::get<layerIndex>(layerArrays).AllocBuffers(allocNum);
				});
		}

		size_t GetNumWeights()
		{
			size_t numWeights = 0;

			ForEachIndex<sizeof...(LayerArrays)>([&](auto layerIndex)
				{
					numWeights += std::get<layerIndex>(layerArrays).GetNumWeights();
				});

			numWeights++; // headScale;

			return numWeights;
		}

		void SetWeights(std::vector<float> weights)
		{
			size_t numWeights = GetNumWeights();

			if (numWeights != weights.size())
			{
				std::stringstream str;
				str << "Wrong number of weights. Expected " << numWeights << " but got " << weights.size();
				throw std::runtime_error(str.str());
			}

			std::vector<float>::iterator it = weights.begin();

			ForEachIndex<sizeof...(LayerArrays)>([&](auto layerIndex)
				{
					std::get<layerIndex>(layerArrays).SetWeights(it);
				});

			headScale = *(it++);
		}

		size_t GetMaxFrames()
		{
			return WAVENET_MAX_NUM_FRAMES;
		}

		auto& GetLayerArrays()
		{
			return layerArrays;
		}

		T GetHeadScale()
		{
			return headScale;
		}

		void Prewarm()
		{
			ChannelBuffer<T, 1, 1> condition;
			condition.GetData()[0] = 0;

			ChannelBuffer<T, headLayerChannels, 1> headArray;
			headArray.SetZero();

			ForEachIndex<sizeof...(LayerArrays)>([&](auto layerIndex)
				{
					if constexpr (layerIndex == 0)
					{
						std::get<layerIndex>(layerArrays).Prewarm(condition, condition, headArray);
					}
					else
					{
						std::get<layerIndex>(layerArrays).Prewarm(std::get<layerIndex - 1>(layerArrays).arrayOutputs.Slice(1), condition, std::get<layerIndex - 1>(layerArrays).headOutputs.Slice(1));
					}
				});
		}

		void Process(const T* input, T* output, const size_t numFrames)
		{
			ChannelBuffer<T, 1, WAVENET_MAX_NUM_FRAMES> condition;
			std::memcpy(condition.GetData(), input, numFrames * sizeof(T));

			ChannelBuffer<T, headLayerChannels, WAVENET_MAX_NUM_FRAMES> headArray;
			headArray.SetZero();

			auto conditionSpan = condition.Slice(numFrames);
			auto headArraySpan = headArray.Slice(numFrames);

			ForEachIndex<sizeof...(LayerArrays)>([&](auto layerIndex)
				{
					if constexpr (layerIndex == 0)
					{
						std::get<layerIndex>(layerArrays).template Process<(LastLayerArray > 0)>(conditionSpan, conditionSpan, headArraySpan);
					}
					else if constexpr (layerIndex == LastLayerArray)
					{
						std::get<layerIndex>(layerArrays).template Process<false>(std::get<layerIndex - 1>(layerArrays).arrayOutputs.Slice(numFrames), conditionSpan, std::get<layerIndex - 1>(layerArrays).headOutputs.Slice(numFrames));
					}
					else
					{
						std::get<layerIndex>(layerArrays).Process(std::get<layerIndex - 1>(layerArrays).arrayOutputs.Slice(numFrames), conditionSpan, std::get<layerIndex - 1>(layerArrays).headOutputs.Slice(numFrames));
					}
				});

			T* finalHeadArray = std::get<sizeof...(LayerArrays) - 1>(layerArrays).headOutputs.GetData();

			for (size_t i = 0; i < numFrames; i++)
			{
				output[i] = headScale * finalHeadArray[i];
			}
		}

	private:
		std::tuple<LayerArrays...> layerArrays;
		T headScale;
	};
}
