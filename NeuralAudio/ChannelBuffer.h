#pragma once

#include <algorithm>
#include <cassert>
#include <cstring>
#include <array>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/Core>

constexpr size_t CHANNEL_BUFFER_ALIGN = 32;

namespace NeuralAudio
{
	// Use as the number of channels for buffers and spans where it is only known at runtime
	constexpr int DynamicChannels = Eigen::Dynamic;

	template<typename T, int Channels>
	class ChannelRowSpan;

	// Takes no space when the number of channels is fixed
	template<int Channels>
	class ChannelCount
	{
		public:
			static constexpr size_t GetNumChannels() { return Channels; }
	};

	template<>
	class ChannelCount<DynamicChannels>
	{
		public:
			explicit ChannelCount(size_t numChannels = 0) :
				numChannels(numChannels)
			{
			}

			size_t GetNumChannels() const { return numChannels; }

		private:
			size_t numChannels;
	};

	template<typename T, int Channels>
	class ChannelBufferBase : public ChannelCount<Channels>
	{
		public:
			using ChannelCount<Channels>::ChannelCount;

			virtual size_t GetSize() const { return 0; }
			virtual size_t GetNumCols() const { return 0; }
			virtual T* GetData() { return nullptr; }
			virtual T* GetData(size_t startCol)
			{
				(void)startCol;

				return nullptr;
			}
			virtual const T* GetDataConst() const { return nullptr; }
			virtual const T* GetDataConst(size_t startCol) const
			{
				(void)startCol;

				return nullptr;
			}
			virtual void SetZero() {}
			virtual void SetZero(size_t startCol, size_t numCols) = 0;
			virtual T& operator()(size_t row, size_t col) = 0;

			virtual const T& operator()(size_t row, size_t col) const = 0;
	};

	template<typename T, int Channels, int Cols>
	class ChannelBuffer : public ChannelBufferBase<T, Channels>
	{
		public:
			ChannelBuffer()
			{
			}
			
			size_t GetSize() const override
			{
				return (size_t)(Channels * Cols);
			}

			size_t GetNumCols() const override
			{
				return Cols;
			}

			T* GetData() override
			{
				return data[0].data();
			}

			const T* GetDataConst() const override
			{
				return data[0].data();
			}

			T* GetData(size_t startCol) override
			{
				return data[startCol].data();
			}

			const T* GetDataConst(size_t startCol) const override
			{
				return data[startCol].data();
			}

			void SetZero() override
			{
				for (auto& col : data) {
					col.fill(0);
				}
			}

			void SetZero(size_t startCol, size_t numCols) override
			{
				for (size_t col = 0; col < numCols; col++)
					data[startCol + col].fill(0);
			}

			T& operator()(size_t row, size_t col) override
			{
				return data[col][row];
			}

			const T& operator()(size_t row, size_t col) const override
			{
				return data[col][row];
			}

			const ChannelRowSpan<T, Channels> Slice(size_t startCol, size_t numCols)
			{
				return ChannelRowSpan<T, Channels>(this, startCol, numCols);
			}

			const ChannelRowSpan<T, Channels> Slice(size_t numCols)
			{					
				return ChannelRowSpan<T, Channels>(this, numCols);
			}

			const Eigen::Map<Eigen::Matrix<T, Channels, Cols>> GetEigenMap()
			{
				return Eigen::Map<Eigen::Matrix<T, Channels, Cols>>(GetData(), Channels, GetNumCols());
			}

			const Eigen::Map<const Eigen::Matrix<T, Channels, Cols>> GetEigenMapConst() const
			{
				return Eigen::Map<const Eigen::Matrix<T, Channels, Cols>>(GetDataConst(), Channels, GetNumCols());
			}

			Eigen::Map<Eigen::Matrix<T, Cols, Channels, Eigen::RowMajor>> GetEigenMapTransposed()
			{
				return Eigen::Map<Eigen::Matrix<T, Cols, Channels, Eigen::RowMajor>>(GetData(), Channels, GetNumCols());
			}

			const Eigen::Map<const Eigen::Matrix<T, Cols, Channels, Eigen::RowMajor>> GetEigenMapTransposedConst() const
			{
				return Eigen::Map<const Eigen::Matrix<T, Cols, Channels, Eigen::RowMajor>>(GetDataConst(), Channels, GetNumCols());
			}

	private:
			alignas(CHANNEL_BUFFER_ALIGN) std::array<std::array<T, Channels>, Cols> data;
	};


	template<typename T, int Channels>
	class ChannelBufferDynamic : public ChannelBufferBase<T, Channels>
	{
	public:
		using ChannelBufferBase<T, Channels>::GetNumChannels;

		ChannelBufferDynamic()
		{
			numCols = 0;
			data = nullptr;
		}

		ChannelBufferDynamic(T* data, size_t numCols) :
			data(data),
			numCols(numCols)
		{
			static_assert(Channels != DynamicChannels, "The number of channels is needed as well");
		}

		// For DynamicChannels
		ChannelBufferDynamic(T* data, size_t numChannels, size_t numCols) :
			ChannelBufferBase<T, Channels>(numChannels),
			data(data),
			numCols(numCols)
		{
		}

		size_t GetSize() const override
		{
			return GetNumChannels() * numCols;
		}

		size_t GetNumCols() const override
		{
			return numCols;
		}

		T* GetData() override
		{
			return data;
		}

		const T* GetDataConst() const override
		{
			return data;
		}

		T* GetData(size_t startCol) override
		{
			return data + (startCol * GetNumChannels());
		}

		const T* GetDataConst(size_t startCol) const override
		{
			return data + (startCol * GetNumChannels());
		}

		void SetZero() override
		{
			std::fill(data, data + GetSize(), 0);
		}

		void SetZero(size_t startCol, size_t numCols) override
		{
			std::fill(data + (startCol * GetNumChannels()), data + ((startCol + numCols) * GetNumChannels()), 0);
		}

		T& operator()(size_t row, size_t col) override
		{
			return data[(col * GetNumChannels()) + row];
		}

		const T& operator()(size_t row, size_t col) const override
		{
			return data[(col * GetNumChannels()) + row];
		}

		const ChannelRowSpan<T, Channels> Slice(size_t startCol, size_t numCols)
		{
			return ChannelRowSpan<T, Channels>(this, startCol, numCols);
		}

		const ChannelRowSpan<T, Channels> Slice(size_t numCols)
		{
			return ChannelRowSpan<T, Channels>(this, numCols);
		}

		const Eigen::Map<Eigen::Matrix<T, Channels, Eigen::Dynamic>> GetEigenMap()
		{
			return Eigen::Map<Eigen::Matrix<T, Channels, Eigen::Dynamic>>(GetData(), GetNumChannels(), GetNumCols());
		}

		const Eigen::Map<const Eigen::Matrix<T, Channels, Eigen::Dynamic>> GetEigenMapConst() const
		{
			return Eigen::Map<const Eigen::Matrix<T, Channels, Eigen::Dynamic>>(GetDataConst(), GetNumChannels(), GetNumCols());
		}

		Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>> GetEigenMapTransposed()
		{
			return Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>>(GetData(), GetNumChannels(), GetNumCols());
		}

		const Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>> GetEigenMapTransposedConst() const
		{
			return Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>>(GetDataConst(), GetNumChannels(), GetNumCols());
		}

	protected:
		T* data;
		size_t numCols;
	};

	// A buffer that owns its memory, for when neither the number of channels or columns are known at compile time
	template<typename T>
	class ChannelBufferAllocated : public ChannelBufferDynamic<T, DynamicChannels>
	{
	public:
		ChannelBufferAllocated(size_t numChannels, size_t numCols) :
			ChannelBufferDynamic<T, DynamicChannels>(nullptr, numChannels, numCols),
			storage(numChannels * numCols, T(0))
		{
			this->data = storage.data();
		}

		ChannelBufferAllocated(const ChannelBufferAllocated& other) :
			ChannelBufferDynamic<T, DynamicChannels>(other),
			storage(other.storage)
		{
			this->data = storage.data();
		}

		ChannelBufferAllocated& operator=(const ChannelBufferAllocated& other)
		{
			ChannelBufferDynamic<T, DynamicChannels>::operator=(other);

			storage = other.storage;
			this->data = storage.data();

			return *this;
		}

	private:
		std::vector<T, Eigen::aligned_allocator<T>> storage;
	};

	template<typename T, int Channels>
	class ChannelRowSpan
	{
		public:
			ChannelRowSpan(ChannelBufferBase<T, Channels>& baseBuffer) :
				buffer(&baseBuffer),
				startCol(0),
				numCols(baseBuffer.GetNumCols())
			{
			}

			ChannelRowSpan(ChannelBufferBase<T, Channels>* baseBuffer) :
				buffer(baseBuffer),
				startCol(0),
				numCols(baseBuffer->GetNumCols())
			{
			
			}

			ChannelRowSpan(ChannelBufferBase<T, Channels>* baseBuffer, size_t startCol, size_t numCols) :
				buffer(baseBuffer),
				startCol(startCol),
				numCols(numCols)
			{
				assert(startCol >= 0);
				assert(numCols <= (baseBuffer->GetNumCols() - startCol));
			}

			ChannelRowSpan(ChannelBufferBase<T, Channels>* baseBuffer, size_t numCols) :
				buffer(baseBuffer),
				startCol(0),
				numCols(numCols)
			{
				assert(numCols <= baseBuffer->GetNumCols());
			}

			const ChannelRowSpan<T, Channels> Slice(size_t startCol, size_t numCols) const
			{
				return ChannelRowSpan<T, Channels>(buffer, this->startCol + startCol, numCols);
			}

			const ChannelRowSpan<T, Channels> Slice(size_t numCols) const
			{
				return ChannelRowSpan<T, Channels>(buffer, this->startCol, numCols);
			}

			size_t GetSize() const
			{
				return GetNumChannels() * GetNumCols();
			}

			size_t GetNumCols() const
			{
				return numCols;
			}

			size_t GetNumChannels() const
			{
				return buffer->GetNumChannels();
			}

			void SetZero() const
			{
				buffer->SetZero(startCol, numCols);
			}

			T& operator()(size_t row, size_t col)
			{
				return (*buffer)(row, startCol + col);
			}

			const T& operator()(size_t row, size_t col) const
			{
				return (*buffer)(row, startCol + col);
			}

			T* GetData() const
			{				
				return buffer->GetData(startCol);
			}

			const T* GetDataConst() const
			{
				return buffer->GetDataConst(startCol);
			}

			T* GetData(size_t startCol) const
			{
				return buffer->GetData(this->startCol + startCol);
			}

			const T* GetDataConst(size_t startCol) const
			{
				return buffer->GetDataConst(this->startCol + startCol);
			}

			Eigen::Map<Eigen::Matrix<T, Channels, Eigen::Dynamic>> GetEigenMap() const
			{
				return Eigen::Map<Eigen::Matrix<T, Channels, Eigen::Dynamic>>(GetData(), GetNumChannels(), numCols);
			}

			const Eigen::Map<const Eigen::Matrix<T, Channels, Eigen::Dynamic>> GetEigenMapConst() const
			{
				return Eigen::Map<const Eigen::Matrix<T, Channels, Eigen::Dynamic>>(GetDataConst(), GetNumChannels(), numCols);
			}

			Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>> GetEigenMapTransposed()
			{
				return Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>>(GetData(), GetNumChannels(), numCols);
			}

			const Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>> GetEigenMapTransposedConst() const
			{
				return Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Channels, Eigen::RowMajor>>(GetDataConst(), GetNumChannels(), numCols);
			}

			// The spans can overlap
			void CopyData(const ChannelRowSpan<T, Channels>& srcSpan) const
			{
				assert(srcSpan.GetSize() == GetSize());

				const T* srcPtr = srcSpan.GetDataConst();
				T* destPtr = GetData();

				memmove(destPtr, srcPtr, GetSize() * sizeof(T));
			}

			void AddData(const ChannelRowSpan<T, Channels>& srcSpan) const
			{
				assert(srcSpan.GetSize() == GetSize());

				GetEigenMap().noalias() += srcSpan.GetEigenMapConst();
			}

		private:
			ChannelBufferBase<T, Channels>* const buffer;
			const size_t startCol;
			const size_t numCols;
	};
}