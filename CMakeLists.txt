# SPDX-FileCopyrightText: 2024 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.10)

# The NeuralAudio version. NeuralAudio::GetVersion() reports it.
project(NeuralAudio VERSION 0.2.0)

add_subdirectory(NeuralAudio)
add_subdirectory(NeuralAudioCAPI)

option(BUILD_UTILS "Build NeuralAudio utils" OFF)
if(BUILD_UTILS)
    message(STATUS "Building NeuralAudio Utils")
    add_subdirectory(Utils)
else()
    message(STATUS "NOT Building NeuralAudio Utils")
endif()
