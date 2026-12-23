# SPDX-FileCopyrightText: 2024 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.10)

# When NeuralAudio is built on its own: the static MSVC runtime, so that the C API doesn't need the Visual C++
# redistributable, and the oldest macOS it runs on. A project that includes NeuralAudio makes its own choices.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	set(NEURALAUDIO_TOP_LEVEL ON)

	set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
	cmake_policy(SET CMP0091 NEW)
	set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

	if(NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
		set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS version")
	endif()
else()
	set(NEURALAUDIO_TOP_LEVEL OFF)
endif()

# The NeuralAudio version. NeuralAudio::GetVersion() reports it.
project(NeuralAudio VERSION 0.2.0)

option(BUILD_CAPI "Build the C API shared library" ON)

# x64 gets a second build of the C API, for AVX2 and FMA. The C# wrapper chooses between them when it runs.
if(NEURALAUDIO_TOP_LEVEL AND BUILD_CAPI AND (CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|x64)$"))
	set(BUILD_CAPI_AVX2_DEFAULT ON)
else()
	set(BUILD_CAPI_AVX2_DEFAULT OFF)
endif()

option(BUILD_CAPI_AVX2 "Build the C API shared library for AVX2 too" ${BUILD_CAPI_AVX2_DEFAULT})

add_subdirectory(NeuralAudio)

if(BUILD_CAPI)
	add_subdirectory(NeuralAudioCAPI)
endif()

option(BUILD_UTILS "Build NeuralAudio utils" OFF)
if(BUILD_UTILS)
    message(STATUS "Building NeuralAudio Utils")
    add_subdirectory(Utils)
else()
    message(STATUS "NOT Building NeuralAudio Utils")
endif()
