#pragma once
#include "utils.h"
#include "base_op.h"

namespace jittor
{
    // Empty axes denote a contiguous copy in logical order.
    bool acl_permute(Var *src, Var *out, const std::vector<int64_t> &axes = {});
    bool acl_permute_into(Var *src, void *dst, int64_t bytes,
                          const std::vector<int64_t> &axes = {});

    class TransposeOpRunner : public BaseOpRunner
    {
    protected:
        // Plan against logical strides before constructing any ACL descriptors.
        void setupInputDesc() override { inputTensors.resize(1, nullptr); }
        void setupOutputDesc() override { outputTensors.resize(1, nullptr); }
        void executeOp(AclOpRegistry::const_iterator &it) override;

    public:
        TransposeOpRunner();
        bool permute(Var *src, void *dst, int64_t bytes,
                     const std::vector<int64_t> &axes);
    };

}
