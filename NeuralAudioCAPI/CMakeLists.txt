# SPDX-FileCopyrightText: 2025 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: MIT

set(CMAKE_CXX_STANDARD 20)

set(SOURCES NeuralAudioCApi.h NeuralAudioCApi.cpp)

# The C API as a shared library, from one of the builds of NeuralAudio
function(neuralaudio_add_capi name library)
	add_library(${name} SHARED ${SOURCES})

	target_compile_definitions(${name} PRIVATE NEURALAUDIO_CAPI_EXPORTS)
	target_include_directories(${name} PRIVATE ../NeuralAudio)
	target_include_directories(${name} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
	target_link_libraries(${name} PRIVATE ${library})

	set_target_properties(${name} PROPERTIES
		CXX_VISIBILITY_PRESET hidden
		VISIBILITY_INLINES_HIDDEN ON)

	# Export the C API and nothing else (the C++ code would clash with another copy loaded in the same process, such as in
	# another plugin), and on Linux, link the C++ runtime in. Windows only exports what is marked.
	if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
		target_link_options(${name} PRIVATE "LINKER:--version-script=${CAPI_EXPORTS_FILE}" -static-libstdc++ -static-libgcc)
	elseif(APPLE)
		target_link_options(${name} PRIVATE "LINKER:-exported_symbols_list,${CAPI_EXPORTS_FILE}")
	endif()
endfunction()

# The list of exports for the linker, from the functions marked NA_EXTERN in the header
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE)
	set(CAPI_EXPORTS_FILE ${CMAKE_CURRENT_BINARY_DIR}/NeuralAudioCAPI.exports)

	set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS NeuralAudioCApi.h)
	file(STRINGS NeuralAudioCApi.h DECLARATIONS REGEX "^NA_EXTERN .*\\(")

	set(EXPORTS "")
	foreach(DECLARATION IN LISTS DECLARATIONS)
		string(REGEX REPLACE "^NA_EXTERN [^(]*[ *]([A-Za-z0-9_]+)\\(.*" "\\1" FUNCTION_NAME "${DECLARATION}")

		if(APPLE)
			string(APPEND EXPORTS "_${FUNCTION_NAME}\n")
		else()
			string(APPEND EXPORTS "${FUNCTION_NAME};\n")
		endif()
	endforeach()

	if(APPLE)
		file(WRITE ${CAPI_EXPORTS_FILE} "${EXPORTS}")
	else()
		file(WRITE ${CAPI_EXPORTS_FILE} "{\nglobal:\n${EXPORTS}local:\n*;\n};\n")
	endif()
endif()

neuralaudio_add_capi(NeuralAudioCAPI NeuralAudio)

if(TARGET NeuralAudio-avx2)
	neuralaudio_add_capi(NeuralAudioCAPI-avx2 NeuralAudio-avx2)
endif()

source_group(NeuralAudioCAPI FILES ${SOURCES})
