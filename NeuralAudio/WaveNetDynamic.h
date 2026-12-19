// SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

// Based on WaveNet model structure from https://github.com/sdatkinson/NeuralAmpModelerCore
// with some template ideas from https://github.com/jatinchowdhury18/RTNeural-NAM

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "Activation.h"
#include "ChannelBuffer.h"
#include "Conv1DDynamic.h"
#include "DenseDynamic.h"

namespace NeuralAudio
{
	struct WaveNetLayerArrayConfig
	{
		size_t InputSize = 1;
		size_t ConditionSize = 1;
		size_t Channels = 1;
		std::vector<size_t> KernelSizes;				// One per layer
		std::vector<size_t> Dilations;					// One per layer
		std::vector<EActivationType> Activations;		// One per layer
		size_t HeadSize = 1;
		size_t HeadKernelSize = 1;
		size_t HeadDilation = 1;
		bool HasHeadBias = false;
	};

	class WaveNetLayer
	{
	private:
		Conv1D conv1D;
		DenseLayer inputMixin;
		DenseLayer oneByOne;
		EActivationType activation;

	public:
		WaveNetLayer(size_t conditionSize, size_t channels, size_t kernelSize, size_t dilation, EActivationType activation) :
			conv1D(channels, channels, kernelSize, true, dilation),
			inputMixin(conditionSize, channels, false),
			oneByOne(channels, channels, true),
			activation(activation)
		{
		}

		ChannelHistoryBuffer& GetChannelBuffer()
		{
			return conv1D.GetChannelBuffer();
		}

		DynamicSpan GetInputBuffer(const size_t numFrames)
		{
			return conv1D.GetInputBuffer(numFrames);
		}

		size_t GetReceptiveFieldSize() const
		{
			return conv1D.GetReceptiveFieldSize();
		}

		size_t GetNumWeights() const
		{
			return conv1D.GetNumWeights() + inputMixin.GetNumWeights() + oneByOne.GetNumWeights();
		}

		void SetWeights(std::vector<float>::iterator& weights)
		{
			conv1D.SetWeights(weights);
			inputMixin.SetWeights(weights);
			oneByOne.SetWeights(weights);
		}

		// "block" is working space, with the same size as the output
		void Process(const DynamicSpan& condition, DynamicSpan block, const DynamicSpan& headInput, const DynamicSpan& output, const bool needOutput = true)
		{
			conv1D.Process(block);

			inputMixin.ProcessAcc(condition, block);

			if (activation == EActivationType::Tanh)
			{
				WAVENET_MATH<float>::template Tanh<DynamicChannels>(block);
			}
			else
			{
				WAVENET_MATH<float>::template LeakyReLU<DynamicChannels>(block);
			}

			headInput.AddData(block);

			if (needOutput)
			{
				oneByOne.Process(block, output);

				output.AddData(conv1D.GetInputBuffer(output.GetNumCols()));
			}
		}
	};

	class WaveNetLayerArray
	{
	private:
		std::vector<WaveNetLayer> layers;
		DenseLayer rechannel;
		Conv1D headRechannel;
		DynamicBuffer state;
		DynamicBuffer arrayOutputs;
		DynamicBuffer headOutputs;

	public:
		WaveNetLayerArray(const WaveNetLayerArrayConfig& config) :
			rechannel(config.InputSize, config.Channels, false),
			headRechannel(config.Channels, config.HeadSize, config.HeadKernelSize, config.HasHeadBias, config.HeadDilation),
			state(config.Channels, WAVENET_MAX_NUM_FRAMES),
			arrayOutputs(config.Channels, WAVENET_MAX_NUM_FRAMES),
			headOutputs(config.HeadSize, WAVENET_MAX_NUM_FRAMES)
		{
			for (size_t i = 0; i < config.Dilations.size(); i++)
			{
				layers.push_back(WaveNetLayer(config.ConditionSize, config.Channels, config.KernelSizes[i], config.Dilations[i], config.Activations[i]));
			}
		}

		DynamicSpan GetArrayOutputs(const size_t numFrames)
		{
			return arrayOutputs.Slice(numFrames);
		}

		DynamicSpan GetHeadOutputs(const size_t numFrames)
		{
			return headOutputs.Slice(numFrames);
		}

		size_t GetReceptiveFieldSize() const
		{
			size_t receptiveFieldSize = headRechannel.GetReceptiveFieldSize();

			for (auto& layer : layers)
			{
				receptiveFieldSize += layer.GetReceptiveFieldSize();
			}

			return receptiveFieldSize;
		}

		size_t AllocBuffers(size_t allocNum)
		{
			for (auto& layer : layers)
			{
				layer.GetChannelBuffer().AllocBuffer(allocNum++);
			}

			headRechannel.GetChannelBuffer().AllocBuffer(allocNum++);

			return allocNum;
		}

		size_t GetNumWeights() const
		{
			size_t numWeights = rechannel.GetNumWeights() + headRechannel.GetNumWeights();

			for (auto& layer : layers)
			{
				numWeights += layer.GetNumWeights();
			}

			return numWeights;
		}

		void SetWeights(std::vector<float>::iterator& weights)
		{
			rechannel.SetWeights(weights);

			for (auto& layer : layers)
			{
				layer.SetWeights(weights);
			}

			headRechannel.SetWeights(weights);
		}

		void Prewarm(const DynamicSpan& layerInputs, const DynamicSpan& condition, const DynamicSpan& headInputs)
		{
			const size_t lastLayer = layers.size() - 1;

			rechannel.Process(layerInputs, layers[0].GetInputBuffer(1));

			for (size_t layerIndex = 0; layerIndex < layers.size(); layerIndex++)
			{
				layers[layerIndex].GetChannelBuffer().CopyBuffer();

				if (layerIndex == lastLayer)
				{
					layers[layerIndex].Process(condition, state.Slice(1), headInputs, arrayOutputs.Slice(1));
				}
				else
				{
					layers[layerIndex].Process(condition, state.Slice(1), headInputs, layers[layerIndex + 1].GetInputBuffer(1));
				}
			}

			headRechannel.GetInputBuffer(1).CopyData(headInputs);
			headRechannel.GetChannelBuffer().CopyBuffer();
			headRechannel.Process(headOutputs.Slice(1));
		}

		void Process(const DynamicSpan& layerInputs, const DynamicSpan& condition, const DynamicSpan& headInputs, const bool needOutput)
		{
			const size_t numFrames = condition.GetNumCols();
			const size_t lastLayer = layers.size() - 1;

			rechannel.Process(layerInputs, layers[0].GetInputBuffer(numFrames));

			for (size_t layerIndex = 0; layerIndex < layers.size(); layerIndex++)
			{
				if (layerIndex == lastLayer)
				{
					layers[layerIndex].Process(condition, state.Slice(numFrames), headInputs, arrayOutputs.Slice(numFrames), needOutput);
				}
				else
				{
					layers[layerIndex].Process(condition, state.Slice(numFrames), headInputs, layers[layerIndex + 1].GetInputBuffer(numFrames));
				}

				layers[layerIndex].GetChannelBuffer().AdvanceFrames(numFrames);
			}

			headRechannel.GetInputBuffer(numFrames).CopyData(headInputs);
			headRechannel.Process(headOutputs.Slice(numFrames));
			headRechannel.GetChannelBuffer().AdvanceFrames(numFrames);
		}
	};

	class WaveNetModel
	{
	private:
		std::vector<WaveNetLayerArray> layerArrays;
		DynamicBuffer condition;
		DynamicBuffer headArray;
		float headScale = 1.0f;
		size_t maxFrames = WAVENET_MAX_NUM_FRAMES;

	public:
		WaveNetModel(const std::vector<WaveNetLayerArrayConfig>& layerArrayConfigs) :
			condition(1, WAVENET_MAX_NUM_FRAMES),
			headArray(layerArrayConfigs[0].Channels, WAVENET_MAX_NUM_FRAMES)
		{
			size_t allocNum = 0;

			for (auto& config : layerArrayConfigs)
			{
				layerArrays.push_back(WaveNetLayerArray(config));

				allocNum = layerArrays.back().AllocBuffers(allocNum);
			}
		}

		size_t GetReceptiveFieldSize() const
		{
			size_t receptiveFieldSize = 0;

			for (auto& layerArray : layerArrays)
			{
				receptiveFieldSize += layerArray.GetReceptiveFieldSize();
			}

			return receptiveFieldSize;
		}

		size_t GetNumWeights() const
		{
			size_t numWeights = 1; // headScale

			for (auto& layerArray : layerArrays)
			{
				numWeights += layerArray.GetNumWeights();
			}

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

			for (auto& layerArray : layerArrays)
			{
				layerArray.SetWeights(it);
			}

			headScale = *(it++);
		}

		size_t GetMaxFrames()
		{
			return maxFrames;
		}

		void SetMaxFrames(const size_t frames)
		{
			this->maxFrames = frames;

			if (this->maxFrames > WAVENET_MAX_NUM_FRAMES)
				this->maxFrames = WAVENET_MAX_NUM_FRAMES;
		}

		void Prewarm()
		{
			condition.SetZero();
			headArray.SetZero();

			auto conditionSpan = condition.Slice(1);

			layerArrays[0].Prewarm(conditionSpan, conditionSpan, headArray.Slice(1));

			for (size_t i = 1; i < layerArrays.size(); i++)
			{
				layerArrays[i].Prewarm(layerArrays[i - 1].GetArrayOutputs(1), conditionSpan, layerArrays[i - 1].GetHeadOutputs(1));
			}
		}

		void Process(const float* input, float* output, const size_t numFrames)
		{
			const size_t lastLayerArray = layerArrays.size() - 1;

			auto conditionSpan = condition.Slice(numFrames);
			auto headArraySpan = headArray.Slice(numFrames);

			std::copy(input, input + numFrames, conditionSpan.GetData());
			headArraySpan.SetZero();

			layerArrays[0].Process(conditionSpan, conditionSpan, headArraySpan, lastLayerArray > 0);

			for (size_t i = 1; i < layerArrays.size(); i++)
			{
				layerArrays[i].Process(layerArrays[i - 1].GetArrayOutputs(numFrames), conditionSpan, layerArrays[i - 1].GetHeadOutputs(numFrames), i < lastLayerArray);
			}

			const float* finalHeadArray = layerArrays[lastLayerArray].GetHeadOutputs(numFrames).GetDataConst();

			for (size_t i = 0; i < numFrames; i++)
			{
				output[i] = headScale * finalHeadArray[i];
			}
		}
	};
}
