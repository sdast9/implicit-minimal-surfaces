cmake_minimum_required(VERSION 3.5.0)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

# Maybe stop from CMAKEing in the wrong place
if (CMAKE_BINARY_DIR STREQUAL CMAKE_SOURCE_DIR)
    message(FATAL_ERROR "Source and build directories cannot be the same. Go use the /build directory.")
endif()

# List of .cpp files to be compiled
SET(IMPLICIT_MINIMAL_MATCHING_SRCS
        topology/product_mesh.h
        topology/product_mesh.cpp
        topology/hole_capper.h
        topology/hole_capper.cpp
        topology/topology_preserving_decimator.h
        topology/topology_preserving_decimator.cpp
        topology/topology_preflight.h
        topology/topology_preflight.cpp

        linebundle/coexact_solver.h
        linebundle/cohomology.h
        linebundle/cohomology.cpp
        linebundle/poincare_bundle.h
        linebundle/poincare_bundle.cpp
        linebundle/connection_laplacian.h
        linebundle/connection_laplacian.cpp
        linebundle/singularity_locator.h
        linebundle/singularity_locator.cpp

        utilities/lbfgs.h
        utilities/blopex.h
        utilities/large_buffer.h
        utilities/parallel_for.h
        utilities/vtk_io.h
        utilities/landmark_io.h

        matching/minimal_matching.h
        matching/minimal_matching.cpp
        matching/spectral_initializer.h
        matching/spectral_initializer.cpp
        matching/banded_poincare_solver.h
        matching/banded_poincare_solver.cpp
        matching/coarse_to_fine.h
        matching/coarse_to_fine.cpp

        atlas/shape_model.h
        atlas/shape_model.cpp
        atlas/cohort_atlas.h
        atlas/cohort_atlas.cpp
)

find_package(Threads REQUIRED)

# Create a single library for the project
add_library(implicit-minimal-matching
        ${IMPLICIT_MINIMAL_MATCHING_SRCS})
target_include_directories(implicit-minimal-matching PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(../deps/geometry-central deps/geometry-central)
add_subdirectory(../deps/polyscope deps/polyscope)

set(BLOPEX_ABSTRACT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../deps/blopex/blopex_abstract")
add_library(blopex STATIC
        "${BLOPEX_ABSTRACT_DIR}/krylov/lobpcg.c"
        "${BLOPEX_ABSTRACT_DIR}/multivector/multivector.c"
        "${BLOPEX_ABSTRACT_DIR}/multivector/temp_multivector.c"
        "${BLOPEX_ABSTRACT_DIR}/utilities/fortran_matrix.c"
)
add_library(blopex::blopex ALIAS blopex)
find_package(LAPACK REQUIRED)
target_include_directories(blopex SYSTEM PUBLIC
        "${BLOPEX_ABSTRACT_DIR}/krylov"
        "${BLOPEX_ABSTRACT_DIR}/multivector"
        "${BLOPEX_ABSTRACT_DIR}/utilities"
)
set_target_properties(blopex PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
    target_link_libraries(blopex PUBLIC ${MATH_LIBRARY})
endif()
target_link_libraries(blopex PUBLIC ${LAPACK_LIBRARIES})

# Add all includes and link libraries from dependencies
# The JSON header bundled with Polyscope uses std::allocator::construct (removed
# in C++20). Keep just this reader in a C++17 translation unit.
add_library(ims-atlas-report OBJECT atlas/atlas_report.cpp)
set_target_properties(ims-atlas-report PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED TRUE POSITION_INDEPENDENT_CODE ON)
target_link_libraries(ims-atlas-report PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(implicit-minimal-matching PUBLIC geometry-central blopex::blopex Threads::Threads PRIVATE ims-atlas-report)

# Stream the fitted model digest with the system SHA-256 implementation.
if(NOT APPLE)
    find_package(OpenSSL 1.1 REQUIRED COMPONENTS Crypto)
    target_link_libraries(ims-atlas-report PRIVATE OpenSSL::Crypto)
    target_link_libraries(implicit-minimal-matching PRIVATE OpenSSL::Crypto)
endif()

# Set compiler properties for the library
target_compile_features(implicit-minimal-matching PUBLIC cxx_std_20)
set_target_properties(implicit-minimal-matching PROPERTIES
        CXX_STANDARD_REQUIRED TRUE
        CXX_EXTENSIONS OFF
)
target_compile_definitions(implicit-minimal-matching PUBLIC NOMINMAX _USE_MATH_DEFINES)

# Export symbols if DLL is requested
if(MSVC AND BUILD_SHARED_LIBS)
    set_target_properties(implicit-minimal-matching PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

# Create executables
# Native file/folder chooser for the GUI's "Browse..." buttons.
if(APPLE)
    set(FILE_DIALOG_SRC utilities/file_dialog_macos.mm)
    # Compile as Objective-C++ without needing enable_language(OBJCXX) (CMake >= 3.16),
    # mirroring how the bundled GLFW builds its .m files.
    set_source_files_properties(${FILE_DIALOG_SRC} PROPERTIES
            LANGUAGE CXX
            COMPILE_OPTIONS "-x;objective-c++")
else()
    set(FILE_DIALOG_SRC utilities/file_dialog_stub.cpp)
endif()

add_executable(implicit-minimal-matcher implicit-minimal-matcher.cpp ${FILE_DIALOG_SRC})
target_link_libraries(implicit-minimal-matcher polyscope geometry-central implicit-minimal-matching)
if(APPLE)
    target_link_libraries(implicit-minimal-matcher "-framework AppKit")
endif()
target_include_directories(implicit-minimal-matcher PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../deps/polyscope/deps/args")

add_executable(genus-validation tests/genus_validation.cpp)
target_link_libraries(genus-validation geometry-central implicit-minimal-matching)
