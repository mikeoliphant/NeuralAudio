#pragma once

// Based on WaveNet model structure from https://github.com/sdatkinson/NeuralAmpModelerCore
// with some template ideas from https://github.com/jatinchowdhury18/RTNeural-NAM

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/Core>
#include "Activation.h"
#include "MatMul.h"

#ifndef WAVENET_MAX_NUM_FRAMES
#define WAVENET_MAX_NUM_FRAMES 64
#endif

#ifndef LAYER_ARRAY_BUFFER_PADDING
#define LAYER_ARRAY_BUFFER_PADDING 24
#endif

namespace NeuralAudio
{
	// A dilated convolution for any number of channels and any kernel size.
	//
	// The output channels are split into panels of up to 8 rows. Each panel's weights are stored contiguously, zero-padded
	// to a SIMD-friendly width, and several frames are calculated at once so that the accumulators can stay in registers.
	class Conv1D
	{
	private:
		static constexpr size_t MaxPanelRows = 8;
		size_t inChannels;
		size_t outChannels;
		size_t kernelSize;
		bool doBias;
		size_t dilation;
		Eigen::VectorXf panelWeights;	// For each panel: [kernel][in channel][panel width]
		Eigen::VectorXf panelBias;		// For each panel: [panel width]. Zero if there is no bias

		static constexpr size_t GetPanelWidth(size_t numRows)
		{
			return (numRows > 4) ? 8 : ((numRows > 2) ? 4 : numRows);
		}

		template <size_t NumRows, EOutputInit Init>
		void ProcessPanel(const float* input, float* output, const float* weights, const float* bias, const size_t numFrames) const
		{
			constexpr size_t width = GetPanelWidth(NumRows);

			const size_t kernelStride = inChannels * width;

			TiledConvolution<NumRows, width, Init>::template Process<DefaultTileFrames>(input, output,
				[weights, kernelStride](size_t k) { return weights + (k * kernelStride); }, bias, inChannels, outChannels, kernelSize, dilation, numFrames);
		}

		template <EOutputInit Init>
		void ProcessPanels(const float* input, float* output, const size_t numFrames) const
		{
			const float* weights = panelWeights.data();
			const float* bias = panelBias.data();

			for (size_t row = 0; row < outChannels; row += MaxPanelRows)
			{
				const size_t numRows = std::min(MaxPanelRows, outChannels - row);
				const size_t width = GetPanelWidth(numRows);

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
		Conv1D(size_t inChannels, size_t outChannels, size_t kernelSize, bool doBias, size_t dilation) :
			inChannels(inChannels),
			outChannels(outChannels),
			kernelSize(kernelSize),
			doBias(doBias),
			dilation(dilation)
		{
			size_t paddedRows = 0;

			for (size_t row = 0; row < outChannels; row += MaxPanelRows)
				paddedRows += GetPanelWidth(std::min(MaxPanelRows, outChannels - row));

			panelWeights.setZero(paddedRows * inChannels * kernelSize);
			panelBias.setZero(paddedRows);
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
			// All panels before the last one have MaxPanelRows rows, so a panel's offset only depends on its first row
			for (size_t i = 0; i < outChannels; i++)
			{
				const size_t panelRow = i % MaxPanelRows;
				const size_t panelStart = i - panelRow;
				const size_t width = GetPanelWidth(std::min(MaxPanelRows, outChannels - panelStart));

				float* weights = panelWeights.data() + (panelStart * inChannels * kernelSize);

				for (size_t j = 0; j < inChannels; j++)
					for (size_t k = 0; k < kernelSize; k++)
						weights[(((k * inChannels) + j) * width) + panelRow] = *(inWeights++);
			}

			if (doBias)
			{
				for (size_t i = 0; i < outChannels; i++)
					panelBias(i) = *(inWeights++);
			}
		}

		// "input" is the first frame to process. It must be preceded by GetReceptiveFieldSize() frames of history.
		void Process(const float* input, float* output, const size_t numFrames) const
		{
			ProcessPanels<EOutputInit::Colwise>(input, output, numFrames);
		}

		// Adds to the output. Only for layers without a bias.
		void ProcessAcc(const float* input, float* output, const size_t numFrames) const
		{
			ProcessPanels<EOutputInit::Accumulate>(input, output, numFrames);
		}
	};

	class DenseLayer : public Conv1D
	{
	public:
		DenseLayer(size_t inSize, size_t outSize, bool doBias) :
			Conv1D(inSize, outSize, 1, doBias, 1)
		{
		}
	};

	class ChannelHistory
	{
	private:
		size_t receptiveFieldSize;
		size_t bufferStart;
		Eigen::MatrixXf buffer;

	public:
		ChannelHistory(size_t channels, size_t receptiveFieldSize) :
			receptiveFieldSize(receptiveFieldSize),
			bufferStart(receptiveFieldSize),
			buffer(channels, receptiveFieldSize + ((LAYER_ARRAY_BUFFER_PADDING + 1) * WAVENET_MAX_NUM_FRAMES))
		{
			buffer.setZero();
		}

		void AllocBuffer(size_t allocNum)
		{
			// offset prevents buffer rewinds of various layers from happening at the same time
#if (LAYER_ARRAY_BUFFER_PADDING == 0)
			(void)allocNum;

			bufferStart = receptiveFieldSize;
#else
			bufferStart = buffer.cols() - (WAVENET_MAX_NUM_FRAMES * ((allocNum % LAYER_ARRAY_BUFFER_PADDING) + 1));	// Do the modulo to handle cases where LAYER_ARRAY_BUFFER_PADDING is not big enough to handle offset
#endif
		}

		// The current frames, preceded by receptiveFieldSize frames of history
		float* GetData()
		{
			return buffer.col(bufferStart).data();
		}

		auto GetBlock(const size_t numFrames)
		{
			return buffer.middleCols(bufferStart, numFrames);
		}

		void AdvanceFrames(const size_t numFrames)
		{
			bufferStart += numFrames;

			if ((bufferStart + WAVENET_MAX_NUM_FRAMES) > (size_t)buffer.cols())
				RewindBuffer();
		}

		void RewindBuffer()
		{
			// The blocks overlap if the receptive field is bigger than the padding
			std::memmove(buffer.data(), buffer.data() + ((bufferStart - receptiveFieldSize) * buffer.rows()), receptiveFieldSize * buffer.rows() * sizeof(float));

			bufferStart = receptiveFieldSize;
		}

		// Fill the history with the current frame
		void CopyBuffer()
		{
			for (size_t offset = 1; offset < receptiveFieldSize + 1; offset++)
			{
				buffer.col(bufferStart - offset) = buffer.col(bufferStart);
			}
		}
	};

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
		ChannelHistory history;

	public:
		WaveNetLayer(size_t conditionSize, size_t channels, size_t kernelSize, size_t dilation, EActivationType activation) :
			conv1D(channels, channels, kernelSize, true, dilation),
			inputMixin(conditionSize, channels, false),
			oneByOne(channels, channels, true),
			activation(activation),
			history(channels, conv1D.GetReceptiveFieldSize())
		{
		}

		ChannelHistory& GetHistory()
		{
			return history;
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

		// "output" can be null if the residual output isn't needed
		void Process(const float* condition, Eigen::MatrixXf& state, Eigen::MatrixXf& headInput, float* output, const size_t numFrames)
		{
			conv1D.Process(history.GetData(), state.data(), numFrames);

			inputMixin.ProcessAcc(condition, state.data(), numFrames);

			float* data = state.data();
			const size_t size = state.rows() * numFrames;

			if (activation == EActivationType::Tanh)
			{
				for (size_t pos = 0; pos < size; pos++)
					data[pos] = WAVENET_MATH<float>::Tanh(data[pos]);
			}
			else
			{
				for (size_t pos = 0; pos < size; pos++)
					data[pos] = WAVENET_MATH<float>::LeakyReLU(data[pos]);
			}

			headInput.leftCols(numFrames).noalias() += state.leftCols(numFrames);

			if (output != nullptr)
			{
				oneByOne.Process(state.data(), output, numFrames);

				Eigen::Map<Eigen::MatrixXf>(output, state.rows(), numFrames).noalias() += history.GetBlock(numFrames);
			}
		}
	};

	class WaveNetLayerArray
	{
	private:
		size_t channels;
		std::vector<WaveNetLayer> layers;
		DenseLayer rechannel;
		Conv1D headRechannel;
		ChannelHistory headHistory;
		Eigen::MatrixXf state;
		Eigen::MatrixXf arrayOutputs;
		Eigen::MatrixXf headOutputs;

	public:
		WaveNetLayerArray(const WaveNetLayerArrayConfig& config) :
			channels(config.Channels),
			rechannel(config.InputSize, config.Channels, false),
			headRechannel(config.Channels, config.HeadSize, config.HeadKernelSize, config.HasHeadBias, config.HeadDilation),
			headHistory(config.Channels, headRechannel.GetReceptiveFieldSize()),
			state(config.Channels, WAVENET_MAX_NUM_FRAMES),
			arrayOutputs(config.Channels, WAVENET_MAX_NUM_FRAMES),
			headOutputs(config.HeadSize, WAVENET_MAX_NUM_FRAMES)
		{
			for (size_t i = 0; i < config.Dilations.size(); i++)
			{
				layers.push_back(WaveNetLayer(config.ConditionSize, config.Channels, config.KernelSizes[i], config.Dilations[i], config.Activations[i]));
			}

			state.setZero();
			arrayOutputs.setZero();
			headOutputs.setZero();
		}

		Eigen::MatrixXf& GetArrayOutputs()
		{
			return arrayOutputs;
		}

		Eigen::MatrixXf& GetHeadOutputs()
		{
			return headOutputs;
		}

		size_t GetNumChannels() const
		{
			return channels;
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
				layer.GetHistory().AllocBuffer(allocNum++);
			}

			headHistory.AllocBuffer(allocNum++);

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

		void Prewarm(const float* layerInputs, const float* condition, Eigen::MatrixXf& headInputs)
		{
			rechannel.Process(layerInputs, layers[0].GetHistory().GetData(), 1);

			for (size_t layerIndex = 0; layerIndex < layers.size(); layerIndex++)
			{
				const bool isLastLayer = (layerIndex + 1) == layers.size();

				float* output = isLastLayer ? arrayOutputs.data() : layers[layerIndex + 1].GetHistory().GetData();

				layers[layerIndex].GetHistory().CopyBuffer();
				layers[layerIndex].Process(condition, state, headInputs, output, 1);
			}

			headHistory.GetBlock(1) = headInputs.leftCols(1);
			headHistory.CopyBuffer();

			headRechannel.Process(headHistory.GetData(), headOutputs.data(), 1);
		}

		void Process(const float* layerInputs, const float* condition, Eigen::MatrixXf& headInputs, const size_t numFrames, const bool needOutput)
		{
			rechannel.Process(layerInputs, layers[0].GetHistory().GetData(), numFrames);

			for (size_t layerIndex = 0; layerIndex < layers.size(); layerIndex++)
			{
				const bool isLastLayer = (layerIndex + 1) == layers.size();

				float* output = nullptr;

				if (!isLastLayer)
					output = layers[layerIndex + 1].GetHistory().GetData();
				else if (needOutput)
					output = arrayOutputs.data();

				layers[layerIndex].Process(condition, state, headInputs, output, numFrames);
				layers[layerIndex].GetHistory().AdvanceFrames(numFrames);
			}

			headHistory.GetBlock(numFrames) = headInputs.leftCols(numFrames);

			headRechannel.Process(headHistory.GetData(), headOutputs.data(), numFrames);

			headHistory.AdvanceFrames(numFrames);
		}
	};

	class WaveNetModel
	{
	private:
		std::vector<WaveNetLayerArray> layerArrays;
		Eigen::MatrixXf headArray;
		float headScale = 1.0f;
		size_t maxFrames = WAVENET_MAX_NUM_FRAMES;

	public:
		WaveNetModel(const std::vector<WaveNetLayerArrayConfig>& layerArrayConfigs) :
			headArray(layerArrayConfigs[0].Channels, WAVENET_MAX_NUM_FRAMES)
		{
			size_t allocNum = 0;

			for (auto& config : layerArrayConfigs)
			{
				layerArrays.push_back(WaveNetLayerArray(config));

				allocNum = layerArrays.back().AllocBuffers(allocNum);
			}

			headArray.setZero();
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
			const float condition = 0;

			headArray.setZero();

			layerArrays[0].Prewarm(&condition, &condition, headArray);

			for (size_t i = 1; i < layerArrays.size(); i++)
			{
				layerArrays[i].Prewarm(layerArrays[i - 1].GetArrayOutputs().data(), &condition, layerArrays[i - 1].GetHeadOutputs());
			}
		}

		void Process(const float* input, float* output, const size_t numFrames)
		{
			const size_t lastLayerArray = layerArrays.size() - 1;

			headArray.leftCols(numFrames).setZero();

			layerArrays[0].Process(input, input, headArray, numFrames, lastLayerArray > 0);

			for (size_t i = 1; i < layerArrays.size(); i++)
			{
				layerArrays[i].Process(layerArrays[i - 1].GetArrayOutputs().data(), input, layerArrays[i - 1].GetHeadOutputs(), numFrames, i < lastLayerArray);
			}

			const float* finalHeadArray = layerArrays[lastLayerArray].GetHeadOutputs().data();

			for (size_t i = 0; i < numFrames; i++)
			{
				output[i] = headScale * finalHeadArray[i];
			}
		}
	};
}
