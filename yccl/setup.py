import os
import subprocess
import tempfile

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


MPI_HOME = os.environ.get('MPI_HOME', '/usr/local/mpi')


def check_enum_exists(*, enum_value, header):
    """Check if an enum value is defined in a header."""
    test_code = f'''
    #include <{header}>
    int main() {{
        int x = {enum_value};
        (void)x;
        return 0;
    }}
    '''

    with tempfile.TemporaryDirectory() as tmpdir:
        src_file = os.path.join(tmpdir, "test.c")
        with open(src_file, "w") as f:
            f.write(test_code)

        try:
            subprocess.check_call(
                ["gcc", "-c", src_file, "-o", "/dev/null"],
                stderr=subprocess.DEVNULL
            )
            return True
        except subprocess.CalledProcessError:
            return False


# Only the MPI C API is used. Do not pull in Open MPI's legacy C++ bindings.
define_macros = [('OMPI_SKIP_MPICXX', '1')]
if check_enum_exists(enum_value="MLX5DV_CONTEXT_MASK_OOO_RECV_WRS", header="infiniband/mlx5dv.h"):
    print("MLX5DV_CONTEXT_MASK_OOO_RECV_WRS is available")
    define_macros.append(("HAVE_MLX5DV_OOO_RECV_WRS", "1"))
else:
    print("MLX5DV_CONTEXT_MASK_OOO_RECV_WRS is NOT available")


setup(
    ext_modules=[
        CUDAExtension(
            'yccl._C',
            [
                'csrc/allocator.cpp',
                'csrc/host_func_launcher.cpp',
                'csrc/ib_buffer.cpp',
                'csrc/ib_context.cpp',
                'csrc/ib_topology.cpp',
                'csrc/inter_all_to_all.cpp',
                'csrc/multicast_buffer.cpp',
                'csrc/intra_operations.cu',
                'csrc/reduce_postprocess.cu',
                'csrc/schema.cpp',
                'csrc/yccl.cpp',
                'csrc/frontend/mpi_frontend_comm.cpp',
                'csrc/frontend/pg_frontend_comm.cpp',
            ],
            include_dirs=[os.path.join(MPI_HOME, 'include')],
            library_dirs=[os.path.join(MPI_HOME, 'lib')],
            libraries=[
                'mpi',
                ':libibverbs.so.1',
                ':libmlx5.so.1',
                'cuda',
            ],
            extra_compile_args={
                'cxx': [
                    '-O2',
                    '-std=c++20',
                    # https://pybind11.readthedocs.io/en/stable/faq.html#someclass-declared-with-greater-visibility-than-the-type-of-its-field-someclass-member-wattributes
                    '-fvisibility=hidden',
                    '-DFMT_HEADER_ONLY=1',
                ],
                'nvcc': [
                    '-lineinfo',
                    # Restrict codegen to Ampere, Hopper and Blackwell only (i.e., to the GPUs that make sense for distributed training).
                    # Feel free to add additional compute capabilities (e.g. when Rubin drops).
                    '--generate-code=arch=compute_80,code=sm_80',
                    '--generate-code=arch=compute_90,code=sm_90',
                    '--generate-code=arch=compute_100,code=sm_100',
                    '-std=c++20',
                ]
            },
            define_macros=define_macros,
        )
    ],
    cmdclass={'build_ext': BuildExtension},
)
