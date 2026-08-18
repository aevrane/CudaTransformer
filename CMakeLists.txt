cmake_minimum_required(VERSION 3.20)
project(CudaTransformer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA architectures: override with -DCUDA_TRANSFORMER_ARCHITECTURES="86;89" etc.
set(CUDA_TRANSFORMER_ARCHITECTURES "86;89" CACHE STRING
    "Semicolon-separated list of CUDA sm architectures to target")

find_package(CUDAToolkit REQUIRED)

# ── Optional: SentencePiece (only needed for TransformerTokenizer) ─────────────
# Install via vcpkg: vcpkg install sentencepiece
#   cmake -B build -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
# Or set SENTENCEPIECE_ROOT to a vcpkg-style installation root. Skip entirely to use
# binary token shards only (no tokenizer; training with TokenShardReader).
find_package(sentencepiece CONFIG QUIET)
if(NOT sentencepiece_FOUND)
    set(SENTENCEPIECE_ROOT "" CACHE PATH
        "Root of a vcpkg SentencePiece install (optional, e.g. vcpkg_installed/x64-windows)")
    if(SENTENCEPIECE_ROOT)
        set(_sp_absl_components
            absl_flags_commandlineflag_internal absl_flags_program_name
            absl_flags_commandlineflag absl_flags_config absl_flags_marshalling
            absl_flags_private_handle_accessor absl_flags_internal absl_flags_reflection
            absl_utf8_for_code_point absl_decode_rust_punycode absl_flags_usage_internal
            absl_profile_builder absl_flags_usage absl_poison absl_tracing_internal
            absl_borrowed_fixup_buffer absl_demangle_rust absl_log_flags
            absl_log_internal_structured_proto absl_random_internal_entropy_pool
            absl_flags_parse absl_generic_printer_internal absl_hashtable_profiler
        )
        set(_sp_transitive
            "${SENTENCEPIECE_ROOT}/lib/re2.lib"
            "${SENTENCEPIECE_ROOT}/lib/libprotobuf-lite.lib"
            "${SENTENCEPIECE_ROOT}/lib/abseil_dll.lib"
        )
        foreach(_c ${_sp_absl_components})
            list(APPEND _sp_transitive "${SENTENCEPIECE_ROOT}/lib/${_c}.lib")
        endforeach()
        add_library(sentencepiece::sentencepiece UNKNOWN IMPORTED)
        set_target_properties(sentencepiece::sentencepiece PROPERTIES
            IMPORTED_LOCATION "${SENTENCEPIECE_ROOT}/lib/sentencepiece.lib"
            INTERFACE_INCLUDE_DIRECTORIES "${SENTENCEPIECE_ROOT}/include"
            INTERFACE_LINK_LIBRARIES "${_sp_transitive}")
        set(sentencepiece_FOUND TRUE)
    endif()
endif()

enable_testing()

# ── transformer_reference: double-precision CPU reference ─────────────────────
add_library(transformer_reference STATIC
    src/slm/transformer/model/DenseTransformerReference.cpp
    src/slm/transformer/model/TransformerGoldenFixture.cpp
    src/slm/transformer/model/TransformerModel.cpp
)
target_include_directories(transformer_reference PUBLIC include)
target_compile_features(transformer_reference PUBLIC cxx_std_20)

# ── transformer_cuda: GPU-resident Transformer (FP32 ops + resident training) ──
add_library(transformer_cuda STATIC
    src/slm/transformer/CudaDenseTransformerReference.cu
    src/slm/transformer/CudaResidentTransformer.cu
    src/slm/transformer/CudaResidentTransformerExtensions.cpp
)
target_include_directories(transformer_cuda PUBLIC include src/slm/transformer)
set_target_properties(transformer_cuda PROPERTIES CUDA_ARCHITECTURES "${CUDA_TRANSFORMER_ARCHITECTURES}")
target_link_libraries(transformer_cuda PUBLIC
    transformer_reference
    CUDA::cublas
    CUDA::cudart_static)

# ── transformer_training: binary token-shard I/O ─────────────────────────────
add_library(transformer_training STATIC
    src/slm/transformer/training/BinaryTokenReader.cpp
    src/slm/transformer/training/TrainingConfigManager.cpp
    src/slm/transformer/training/TokenizerValidator.cpp
    src/training/TokenShardReader.cpp
    src/training/MambaJsonReader.cpp
)
target_include_directories(transformer_training PUBLIC include)
target_compile_features(transformer_training PUBLIC cxx_std_20)

# ── Optional: TransformerTokenizer (SentencePiece-backed, pimpl) ──────────────
if(sentencepiece_FOUND)
    target_sources(transformer_training PRIVATE
        src/slm/transformer/training/TransformerTokenizer.cpp)
    target_link_libraries(transformer_training PUBLIC sentencepiece::sentencepiece)
    target_compile_definitions(transformer_training PUBLIC HAS_SENTENCEPIECE=1)
    message(STATUS "[CudaTransformer] SentencePiece found — TransformerTokenizer enabled")
else()
    message(STATUS "[CudaTransformer] SentencePiece not found — TransformerTokenizer disabled")
endif()

# ── Primary training executable ────────────────────────────────────────────────
add_executable(transformer_train src/apps/transformer_trainer.cpp)
target_link_libraries(transformer_train PRIVATE transformer_cuda transformer_training)
target_compile_features(transformer_train PUBLIC cxx_std_20)
set_target_properties(transformer_train PROPERTIES CUDA_ARCHITECTURES "${CUDA_TRANSFORMER_ARCHITECTURES}")

# ── Optimized CUDA kernels (off by default — not yet externally validated) ─────
option(USE_TRANSFORMER_OPTIMIZED_KERNELS "Enable optimized CUDA kernels" OFF)
if(USE_TRANSFORMER_OPTIMIZED_KERNELS)
    target_compile_definitions(transformer_cuda PUBLIC USE_OPTIMIZED_KERNELS=1)
    message(STATUS "[CudaTransformer] Optimized kernels enabled")
endif()

# ── Tests: CPU reference ───────────────────────────────────────────────────────
add_executable(transformer_dense_reference_gradcheck
    tests/transformer/transformer_dense_reference_gradcheck.cpp)
target_link_libraries(transformer_dense_reference_gradcheck PRIVATE transformer_reference)
target_compile_features(transformer_dense_reference_gradcheck PUBLIC cxx_std_20)
add_test(NAME TransformerDenseReferenceGradcheck
    COMMAND transformer_dense_reference_gradcheck)

# Golden fixture self-check (validates the bundled .bin reference files)
add_executable(transformer_golden_fixture_tool
    tests/transformer/transformer_golden_fixture_tool.cpp)
target_link_libraries(transformer_golden_fixture_tool PRIVATE transformer_reference)
target_compile_features(transformer_golden_fixture_tool PUBLIC cxx_std_20)
add_test(NAME TransformerGoldenFixtureSelfCheck
    COMMAND transformer_golden_fixture_tool --check "${CMAKE_SOURCE_DIR}/tests/golden")

# ── Tests: CUDA component validation ──────────────────────────────────────────
add_executable(transformer_cuda_validation
    tests/transformer/transformer_cuda_validation.cpp)
target_link_libraries(transformer_cuda_validation PRIVATE transformer_cuda)
target_compile_features(transformer_cuda_validation PUBLIC cxx_std_20)
set_target_properties(transformer_cuda_validation PROPERTIES
    CUDA_ARCHITECTURES "${CUDA_TRANSFORMER_ARCHITECTURES}")

set(FIXTURE_ROOT "${CMAKE_SOURCE_DIR}/tests/golden")
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/results/transformer_validation")
foreach(component IN ITEMS
    rmsnorm rmsnorm_backward rope rope_backward
    attention attention_backward ffn ffn_backward
    tied_embedding tied_embedding_backward
    cross_entropy cross_entropy_backward
    whole_forward whole_backward)
    add_test(NAME "TransformerCuda_${component}"
        COMMAND transformer_cuda_validation --device 0 --component ${component}
                --fixture-root "${FIXTURE_ROOT}"
                --log-file "${CMAKE_BINARY_DIR}/results/transformer_validation/${component}.log")
endforeach()

# ── Optional: GPU benchmark / manual validation executables ───────────────────
add_executable(transformer_production_baseline
    tests/transformer/transformer_production_baseline.cu)
target_link_libraries(transformer_production_baseline PRIVATE transformer_cuda)
set_target_properties(transformer_production_baseline PROPERTIES
    CUDA_ARCHITECTURES "${CUDA_TRANSFORMER_ARCHITECTURES}")

add_executable(transformer_resident_trainer_validation
    tests/transformer/transformer_resident_trainer_validation.cu)
target_link_libraries(transformer_resident_trainer_validation PRIVATE transformer_cuda)
set_target_properties(transformer_resident_trainer_validation PROPERTIES
    CUDA_ARCHITECTURES "${CUDA_TRANSFORMER_ARCHITECTURES}")
