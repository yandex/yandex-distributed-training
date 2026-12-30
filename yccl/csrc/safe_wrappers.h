#pragma once

#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mpi.h>

#include <c10/util/Exception.h>
#include <c10/util/Logging.h>

#define CUDA_OR_DIE(cuda_expr) \
    do { \
        cudaError_t cuda_result = cuda_expr; \
        TORCH_CHECK( \
            cuda_result == cudaSuccess, \
            "CUDA failure at ", __FILE__, ":", __LINE__, ": ", cudaGetErrorString(cuda_result) \
        ); \
    } while (0)

#define CUDA_DRIVER_OR_DIE(cu_expr) \
    do { \
        CUresult cu_result = cu_expr; \
        if (cu_result != CUDA_SUCCESS) { \
            const char* err_str = nullptr; \
            cuGetErrorString(cu_result, &err_str); \
            TORCH_CHECK(false, \
                "CUDA driver API failure at ", __FILE__, ":", __LINE__, ": ", \
                (err_str ? err_str : "Unknown error") \
            ); \
        } \
    } while (0)


#define MPI_OR_DIE(mpi_expr) \
    do { \
        int mpi_result = mpi_expr; \
        TORCH_CHECK( \
            mpi_result == MPI_SUCCESS, \
            "MPI failure at ", __FILE__, ":", __LINE__, ": error code ", mpi_result \
        ); \
    } while (0)

#define IB_OR_DIE(ib_expr) \
    do { \
        int ib_result = ib_expr; \
        TORCH_CHECK( \
            ib_result == 0, \
            "InfiniBand failure at ", __FILE__, ":", __LINE__, ": ", strerror(ib_result) \
        ); \
    } while (0)


template<typename Fn>
void HandleDestructorException(const Fn& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception& ex) {
        LOG(ERROR) << "Exception when " << message << ": " << ex.what();
    } catch (...) {
        LOG(ERROR) << "Unexpected exception when " << message;
    }
}
