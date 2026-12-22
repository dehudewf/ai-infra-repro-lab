// Clean-room AclNN two-stage host invocation sample for SoftplusCustom (Atlas 200I DK A2 / Ascend 310B).
// Illustrates:
//   1. aclInit / aclrtSetDevice / aclrtCreateStream
//   2. Stage 1: aclnnSoftplusCustomGetWorkspaceSize(...)
//   3. Workspace allocation & Stage 2: aclnnSoftplusCustom(...)
//   4. Synchronize, D2H copy, accuracy check vs CPU ref, and clean teardown.
// Build requires Huawei CANN toolkit (-DASCENDC_RUNNER_BUILD).

#include <cmath>
#include <cstdio>
#include <vector>

#ifdef ASCENDC_RUNNER_BUILD
#include "acl/acl.h"
#include "aclnnop/aclnn_softplus_custom.h"
#endif

static inline float ref_softplus(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

int main() {
#ifdef ASCENDC_RUNNER_BUILD
    const int64_t n = 1024;
    std::vector<int64_t> shape = {n};
    std::vector<float> h_x(n), h_y(n, 0.0f);
    for (int64_t i = 0; i < n; ++i) h_x[i] = -10.0f + 0.05f * static_cast<float>(i);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    void *d_x = nullptr, *d_y = nullptr;
    aclrtMalloc(&d_x, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&d_y, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(d_x, n * sizeof(float), h_x.data(), n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* t_x = aclCreateTensor(shape.data(), 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), 1, d_x);
    aclTensor* t_y = aclCreateTensor(shape.data(), 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), 1, d_y);

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus st = aclnnSoftplusCustomGetWorkspaceSize(t_x, t_y, &workspace_size, &executor);
    if (st != 0) {
        std::fprintf(stderr, "[ERROR] GetWorkspaceSize failed: %d\n", st);
        return 1;
    }

    void* workspace = nullptr;
    if (workspace_size > 0) {
        aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    st = aclnnSoftplusCustom(workspace, workspace_size, executor, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(h_y.data(), n * sizeof(float), d_y, n * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    double max_abs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double err = std::fabs(double(h_y[i]) - double(ref_softplus(h_x[i])));
        if (err > max_abs) max_abs = err;
    }
    std::printf("[AclNN SoftplusCustom] n=%lld max_abs=%.3e\n", static_cast<long long>(n), max_abs);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(t_x); aclDestroyTensor(t_y);
    aclrtFree(d_x); aclrtFree(d_y);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#else
    std::printf("[AclNN SoftplusCustom] Built without CANN SDK (-DASCENDC_RUNNER_BUILD); Pending Hardware (Ascend 310B).\n");
    (void)ref_softplus(0.0f);
#endif
    return 0;
}
