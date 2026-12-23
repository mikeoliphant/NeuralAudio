# SPDX-FileCopyrightText: 2024 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

set(CMAKE_CXX_STANDARD 20)

add_definitions(-DNAM_SAMPLE_FLOAT)
add_definitions(-DDSP_SAMPLE_FLOAT)

option(BUILD_RTNEURAL "Build RTNeural" ON)
if(BUILD_RTNEURAL)
    message(STATUS "Building RTNeural models")
    add_definitions(-DBUILD_RTNEURAL)

	option(BUILD_STATIC_RTNEURAL "Build Static RTNeural" OFF)
	if(BUILD_STATIC_RTNEURAL)
		message(STATUS "Building static RTNeural models")
		add_definitions(-DBUILD_STATIC_RTNEURAL)
	else()
		message(STATUS "NOT Building static RTNeural models")
	endif()
else()
	message(STATUS "NOT Building RTNeural models")
endif()

option(BUILD_NAMCORE "Build NAM Core" ON)
if(BUILD_NAMCORE)
	message(STATUS "Building NAM Core implementation")
	add_definitions(-DBUILD_NAMCORE)

	option(NAM_USE_INLINE_GEMM "Use inline matrix multiplications in NAM Core" OFF)
	if(NAM_USE_INLINE_GEMM)
		message(STATUS "Using NAM Core inline matrix multiplications")
		add_definitions(-DNAM_USE_INLINE_GEMM)
	else()
		message(STATUS "NOT using NAM Core inline matrix multiplications")
	endif()

	option(NAM_ENABLE_A2_FAST "Use NAM A2 fast-path WaveNet" ON)
	if(NAM_ENABLE_A2_FAST)
		message(STATUS "Using NAM A2 fast-path WaveNet")
		add_definitions(-DNAM_ENABLE_A2_FAST)

		set(NAM_A2_RING_MODE "1" CACHE STRING "Ring-buffer strategy")
		add_definitions(-DNAM_A2_RING_MODE=${NAM_A2_RING_MODE})
		message(STATUS "Ring-buffer strategy is: ${NAM_A2_RING_MODE}")
	else()
		message(STATUS "NOT using NAM A2 fast-path WaveNet")
	endif()
else()
	message(STATUS "NOT Building NAM Core implementation")
endif()

option(BUILD_INTERNAL_STATIC_WAVENET "Build Internal static WaveNet models" ON)
if(BUILD_INTERNAL_STATIC_WAVENET)
    message(STATUS "Building Internal static WaveNet models")
    add_definitions(-DBUILD_INTERNAL_STATIC_WAVENET)
else()
    message(STATUS "NOT building Internal static WaveNet models")
endif()

option(BUILD_STATIC_INTERNAL_NAMA2 "Build Internal static A2 WaveNet models" ON)
if(BUILD_STATIC_INTERNAL_NAMA2)
    message(STATUS "Building Internal static A2 WaveNet models")
    add_definitions(-DBUILD_STATIC_INTERNAL_NAMA2)
else()
    message(STATUS "NOT building Internal static A2 WaveNet models")
endif()

if(MSVC)
	set(MULTIFRAME_8X8_CONVOLUTION "8" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
else()
	if (CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64)")
		if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "15.0")
			set(MULTIFRAME_8X8_CONVOLUTION "4" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL  "21.0")
			set(MULTIFRAME_8X8_CONVOLUTION "4" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		endif()
	else()
		if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "16.0")
			set(MULTIFRAME_8X8_CONVOLUTION "4" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL  "21.0")
			set(MULTIFRAME_8X8_CONVOLUTION "8" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")
		endif()
	endif()
endif()

# Set default to 0 (automatic) if it isn't already set
set(MULTIFRAME_8X8_CONVOLUTION "0" CACHE STRING "Number of frames for multi-frame convolution (0 = automatic)")

if(MULTIFRAME_8X8_CONVOLUTION GREATER 0)
    message(STATUS "Multi-frame convolution frames: ${MULTIFRAME_8X8_CONVOLUTION}")
    add_definitions(-DMULTIFRAME_8X8_CONVOLUTION=${MULTIFRAME_8X8_CONVOLUTION})
else()
    message(STATUS "Multi-frame convolution frames: automatic (8 with AVX, otherwise 4)")
endif()

set(WAVENET_MATH "FastMath" CACHE STRING "WaveNet math functions")
add_definitions(-DWAVENET_MATH=${WAVENET_MATH})
message(STATUS "WaveNet math is: ${WAVENET_MATH}")

option(BUILD_INTERNAL_STATIC_LSTM "Build Internal static LSTM models" OFF)
if(BUILD_INTERNAL_STATIC_LSTM)
    message(STATUS "Building Internal static LSTM models")
    add_definitions(-DBUILD_INTERNAL_STATIC_LSTM)
else()
    message(STATUS "NOT building Internal static LSTM models")
endif()

set(LSTM_MATH "FastMath" CACHE STRING "LSTM math functions")
add_definitions(-DLSTM_MATH=${LSTM_MATH})
message(STATUS "LSTM math is: ${LSTM_MATH}")

set(DEFAULT_QUALITY_SCALE "1.0" CACHE STRING "Default model quality scale factor")

add_definitions(-DDEFAULT_QUALITY_SCALE=${DEFAULT_QUALITY_SCALE})

message(STATUS "Default model quality scale factor is: ${DEFAULT_QUALITY_SCALE}")

set(DEFAULT_INPUT_DBU "12" CACHE STRING "Default dBu level for input scaling")

add_definitions(-DDEFAULT_INPUT_DBU=${DEFAULT_INPUT_DBU})

message(STATUS "Default input dBu is: ${DEFAULT_INPUT_DBU}")

set(WAVENET_FRAMES "64" CACHE STRING "WaveNet frame size")

add_definitions(-DWAVENET_MAX_NUM_FRAMES=${WAVENET_FRAMES})

message(STATUS "WaveNet frame size is: ${WAVENET_FRAMES}")

set(BUFFER_PADDING "24" CACHE STRING "Convolution buffer padding size")

add_definitions(-DLAYER_ARRAY_BUFFER_PADDING=${BUFFER_PADDING})

message(STATUS "Convolution buffer padding size: ${BUFFER_PADDING}")

if (MSVC)
	set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj")
endif()

set(SOURCES
	NeuralModel.h
	NeuralModel.cpp
	NeuralModelImpl.h
	NAMModel.h
	RTNeuralModel.h
	RTNeuralLoader.cpp
	RTNeuralLoader.h
	Activation.h
	ChannelBuffer.h
	MatMul.h
	Conv1D.h
	Conv1DDynamic.h
	Dense.h
	DenseDynamic.h
	WaveNet.h
	WaveNetDynamic.h
	LSTM.h
	LSTMDynamic.h
	InternalModel.h
	LinearModel.h
	CompositeModel.h
	SequentialModel.h
	TemplateHelper.h)

if(BUILD_NAMCORE)
	set(NAM_SOURCES	../deps/NeuralAmpModelerCore/NAM/activations.h
		../deps/NeuralAmpModelerCore/NAM/activations.cpp
		../deps/NeuralAmpModelerCore/NAM/conv1d.cpp
		../deps/NeuralAmpModelerCore/NAM/conv1d.h
		../deps/NeuralAmpModelerCore/NAM/film.h 
		../deps/NeuralAmpModelerCore/NAM/gating_activations.h
		../deps/NeuralAmpModelerCore/NAM/get_dsp.h
		../deps/NeuralAmpModelerCore/NAM/get_dsp.cpp
		../deps/NeuralAmpModelerCore/NAM/lstm.h
		../deps/NeuralAmpModelerCore/NAM/registry.h
		../deps/NeuralAmpModelerCore/NAM/ring_buffer.h
		../deps/NeuralAmpModelerCore/NAM/ring_buffer.cpp
		../deps/NeuralAmpModelerCore/NAM/slimmable.h
		../deps/NeuralAmpModelerCore/NAM/lstm.cpp
		../deps/NeuralAmpModelerCore/NAM/dsp.h
		../deps/NeuralAmpModelerCore/NAM/dsp.cpp
		../deps/NeuralAmpModelerCore/NAM/container.cpp
		../deps/NeuralAmpModelerCore/NAM/container.h
		../deps/NeuralAmpModelerCore/NAM/nam_file.h
		../deps/NeuralAmpModelerCore/NAM/nam_file.cpp
		../deps/NeuralAmpModelerCore/NAM/wav.h
		../deps/NeuralAmpModelerCore/NAM/wav.cpp
		../deps/NeuralAmpModelerCore/NAM/wavenet/slimmable.cpp
		../deps/NeuralAmpModelerCore/NAM/wavenet/detail.h
		../deps/NeuralAmpModelerCore/NAM/wavenet/params.h
		../deps/NeuralAmpModelerCore/NAM/wavenet/model.h
		../deps/NeuralAmpModelerCore/NAM/wavenet/model.cpp
		../deps/NeuralAmpModelerCore/NAM/standard/a2/model.h
		../deps/NeuralAmpModelerCore/NAM/standard/a2/model.cpp)
endif()

# A build of the library: NeuralAudio, and NeuralAudio-avx2 for the C API's second x64 build
function(neuralaudio_add_library name)
	add_library(${name} OBJECT ${SOURCES} ${NAM_SOURCES})

	# From project() in the top-level CMakeLists.txt. Not CMAKE_PROJECT_VERSION, which is the including project's version.
	target_compile_definitions(${name} PRIVATE NEURALAUDIO_VERSION="${NeuralAudio_VERSION}")

	target_include_directories(${name} PUBLIC ..)
	target_include_directories(${name} SYSTEM PRIVATE ../deps/NeuralAmpModelerCore)
	target_include_directories(${name} SYSTEM PRIVATE ../deps/RTNeural)
	target_include_directories(${name} SYSTEM PRIVATE ../deps/math_approx)
	target_include_directories(${name} SYSTEM PUBLIC ../deps/eigen)

	# Not SYSTEM, since that would make the compiler prefer the older copy of json that RTNeural adds to the include path
	target_include_directories(${name} PUBLIC ../deps/json)

	set_property(TARGET ${name} PROPERTY POSITION_INDEPENDENT_CODE ON)
endfunction()

neuralaudio_add_library(NeuralAudio)

if(BUILD_RTNEURAL)
	# RTNeural asks for CMake 3.5, which CMake 3.31+ warns about. Treat it as 3.10 for RTNeural only (CMake 4.0+).
	set(CMAKE_POLICY_VERSION_MINIMUM 3.10)

	add_subdirectory(../deps/RTNeural RTNeural)

	unset(CMAKE_POLICY_VERSION_MINIMUM)

	target_link_libraries(NeuralAudio LINK_PUBLIC RTNeural)

	# RTNeural includes its own copy of json by relative path. Including ours first makes it use that instead.
	target_precompile_headers(RTNeural PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../deps/json/json.hpp)

	# Replace RTNeural's own copy of Eigen with ours, so that everything is built with the same version
	foreach(INCLUDE_PROPERTY INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES)
		get_target_property(RTNEURAL_INCLUDES RTNeural ${INCLUDE_PROPERTY})
		list(FILTER RTNEURAL_INCLUDES EXCLUDE REGEX "modules/Eigen")
		set_target_properties(RTNeural PROPERTIES ${INCLUDE_PROPERTY} "${RTNEURAL_INCLUDES}")
	endforeach()

	target_include_directories(RTNeural SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../deps/eigen)
endif()
add_subdirectory(../deps/math_approx math_approx)
target_link_libraries(NeuralAudio LINK_PUBLIC math_approx)

# Convolution, for Linear models. Public, so that projects using NeuralAudio can use AudioDsp too. Skipped if the including
# project has already added it.
if(NOT TARGET AudioDsp)
	add_subdirectory(../deps/AudioDsp AudioDsp)
endif()
target_link_libraries(NeuralAudio LINK_PUBLIC AudioDsp)

# The same library for AVX2 and FMA, for the C API. Everything in it is compiled for them, the dependencies too: Eigen's
# types are laid out differently with AVX, so builds with and without it can't be mixed.
if(BUILD_CAPI_AVX2)
	if(NOT WIN32)
		find_package(Threads REQUIRED)	# For AudioDsp
	endif()

	# Adds <target>-avx2, built like target
	function(neuralaudio_add_avx2_copy target)
		get_target_property(TARGET_DIR ${target} SOURCE_DIR)
		get_target_property(TARGET_SOURCES ${target} SOURCES)
		list(TRANSFORM TARGET_SOURCES PREPEND "${TARGET_DIR}/" REGEX "^[^/:]+(/|$)")

		add_library(${target}-avx2 STATIC ${TARGET_SOURCES})

		foreach(COPIED_PROPERTY INCLUDE_DIRECTORIES INTERFACE_INCLUDE_DIRECTORIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
			COMPILE_DEFINITIONS INTERFACE_COMPILE_DEFINITIONS COMPILE_FEATURES INTERFACE_COMPILE_FEATURES
			LINK_LIBRARIES INTERFACE_LINK_LIBRARIES PRECOMPILE_HEADERS LINKER_LANGUAGE POSITION_INDEPENDENT_CODE
			C_VISIBILITY_PRESET CXX_VISIBILITY_PRESET VISIBILITY_INLINES_HIDDEN)

			get_target_property(PROPERTY_VALUE ${target} ${COPIED_PROPERTY})

			if(NOT PROPERTY_VALUE MATCHES "-NOTFOUND$")
				set_property(TARGET ${target}-avx2 PROPERTY ${COPIED_PROPERTY} "${PROPERTY_VALUE}")
			endif()
		endforeach()

		target_compile_options(${target}-avx2 PRIVATE ${AVX2_OPTIONS})
	endfunction()

	set(AVX2_OPTIONS $<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-march=x86-64-v3>)

	neuralaudio_add_library(NeuralAudio-avx2)

	target_compile_options(NeuralAudio-avx2 PUBLIC ${AVX2_OPTIONS})
	target_link_libraries(NeuralAudio-avx2 PUBLIC math_approx)

	foreach(DEPENDENCY RTNeural AudioDsp)
		if(TARGET ${DEPENDENCY})
			neuralaudio_add_avx2_copy(${DEPENDENCY})
			target_link_libraries(NeuralAudio-avx2 PUBLIC ${DEPENDENCY}-avx2)
		endif()
	endforeach()
endif()

source_group(NeuralAudio FILES ${SOURCES})
source_group(NAM FILES ${NAM_SOURCES})

