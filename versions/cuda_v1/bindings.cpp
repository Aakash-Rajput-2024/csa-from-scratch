// One declaration and one m.def per kernel. Your kernels go in .cu files in this folder.
// Copy this folder to start cuda_v2.
#include <torch/extension.h>

torch::Tensor add_one(torch::Tensor x);  // smoke.cu

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_one", &add_one, "smoke test: y = x + 1");
    // m.def("compress", &compress, "...");
}
