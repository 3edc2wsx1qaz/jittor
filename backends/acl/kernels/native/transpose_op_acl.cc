#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <set>
#include <vector>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "transpose_op_acl.h"

namespace jittor
{
    TransposeOpRunner::TransposeOpRunner() : BaseOpRunner("Transpose")
    {
        payload_copy = true;
    }

    namespace {
    using Dims = std::vector<int64_t>;

    struct PermutePass {
        Dims shape, axes;
    };

    struct PermutePlan {
        Dims shape, strides;
        std::vector<PermutePass> passes;
        bool dense = true;
    };

    // A dense permuted view can start from its actual physical axis order.
    // Otherwise preserve logical order and gather through the original strides.
    bool plan_permute(const Dims &shape, const Dims &strides, Dims axes,
                      int64_t count, PermutePlan &plan)
    {
        const int64_t rank = shape.size();
        if (strides.size() != shape.size() || axes.size() != shape.size()) return false;
        Dims source, position(rank, -1);
        int64_t elements = 1, span = 1;
        for (int64_t i = 0; i < rank; ++i) {
            auto &axis = axes[i];
            if (axis < 0) axis += rank;
            if (axis < 0 || axis >= rank || position[axis] >= 0) return false;
            position[axis] = i;
            if (shape[i] <= 0 || elements > INT64_MAX / shape[i] || strides[i] < 0)
                return false;
            elements *= shape[i];
            if (shape[i] == 1) continue;
            if (strides[i] > (INT64_MAX - span) / (shape[i] - 1)) return false;
            span += strides[i] * (shape[i] - 1);
            source.push_back(i);
        }
        if (elements != count) return false;
        if (source.empty()) {
            plan.shape = plan.strides = {1};
            return true;
        }

        std::sort(source.begin(), source.end(), [&](int64_t a, int64_t b) {
            return strides[a] > strides[b];
        });
        int64_t expected = 1;
        for (auto i = source.rbegin(); i != source.rend(); ++i) {
            if (strides[*i] != expected) plan.dense = false;
            expected *= shape[*i];
        }
        if (!plan.dense) std::sort(source.begin(), source.end());

        int64_t target_rank = 0;
        for (auto a : axes)
            if (shape[a] > 1) position[a] = target_rank++;
        Dims group(rank);
        int64_t previous = -1;
        for (auto a : source) {
            if (previous >= 0 && position[a] == position[previous] + 1
                && strides[a] <= INT64_MAX / shape[a]
                && plan.strides.back() == shape[a] * strides[a]) {
                plan.shape.back() *= shape[a];
                plan.strides.back() = strides[a];
            } else {
                plan.shape.push_back(shape[a]);
                plan.strides.push_back(strides[a]);
            }
            group[a] = plan.shape.size() - 1;
            previous = a;
        }
        Dims target;
        for (auto a : axes)
            if (shape[a] > 1 && (target.empty() || target.back() != group[a]))
                target.push_back(group[a]);
        if (std::is_sorted(target.begin(), target.end())) return true;
        if (target.size() <= 8) {
            plan.passes.push_back({plan.shape, target});
            return true;
        }

        Dims order(target.size());
        std::iota(order.begin(), order.end(), 0);
        auto product = [&](size_t begin, size_t end) {
            int64_t n = 1;
            for (size_t i = begin; i < end; ++i) n *= plan.shape[order[i]];
            return n;
        };
        for (size_t i = 0; i < target.size(); ++i) {
            if (order[i] == target[i]) continue;
            size_t j = std::find(order.begin() + i, order.end(), target[i]) - order.begin();
            size_t end = j + 1;
            while (end < order.size() && order[end] == target[i + end - j]) ++end;
            plan.passes.push_back({{product(0, i), product(i, j), product(j, end),
                                    product(end, order.size())}, {0, 2, 1, 3}});
            std::rotate(order.begin() + i, order.begin() + j, order.begin() + end);
        }
        return true;
    }

    bool valid_permute_storage(Var *v)
    {
        if (v->dtype() == ns_complex64) return acl_complex_layout(v);
        const int64_t width = v->dsize();
        if (width <= 0 || v->num < 0 || v->num > INT64_MAX / width || v->size != width * v->num
            || v->has_unresolved_storage_layout() || v->storage_offset_bytes % width
            || (v->storage_strides.size() && v->storage_strides.size() != v->shape.size()))
            return false;
        if (!v->num) return true;
        const int64_t span = v->storage_span_bytes();
        return v->mem_ptr && !(reinterpret_cast<uintptr_t>(v->mem_ptr) % width)
            && span > 0 && span % width == 0 && v->storage_capacity_bytes >= span
            && v->storage_offset_bytes <= static_cast<size_t>(v->storage_capacity_bytes - span);
    }
    } // namespace

    bool TransposeOpRunner::permute(Var *src, void *dst, int64_t bytes, const Dims &axes)
    {
        if (!src || !valid_permute_storage(src) || bytes != src->size) return false;
        const int rank = src->shape.size();
        Dims shape(rank), strides(rank), order = axes;
        if (order.empty()) {
            order.resize(rank);
            std::iota(order.begin(), order.end(), 0);
        }
        if (order.size() != shape.size()) return false;
        for (int i = 0; i < rank; ++i) {
            shape[i] = src->shape[i];
            strides[i] = src->storage_stride(i);
        }
        if (!bytes) return true;
        const int64_t width = src->dsize(), span = src->storage_span_bytes();
        const auto a = reinterpret_cast<uintptr_t>(src->mem_ptr);
        const auto b = reinterpret_cast<uintptr_t>(dst);
        if (!b || b % width || b > UINTPTR_MAX - (bytes - 1) || a > UINTPTR_MAX - (span - 1)
            || (a <= b ? b - a < static_cast<uintptr_t>(span) : a - b < static_cast<uintptr_t>(bytes)))
            return false;
        PermutePlan plan;
        if (!plan_permute(shape, strides, order, src->num, plan)) return false;

        const bool gather = plan.passes.empty() || (!plan.dense && plan.shape.size() > 8);
        const size_t steps = plan.passes.size() + gather;
        ScopedDeviceScratch buffers[2];
        for (size_t i = 0; i < std::min<size_t>(2, steps - 1); ++i)
            buffers[i].init(runtime_executor().temp_allocator, bytes, "ACL transpose");
        auto destination = [&](size_t step) {
            return step + 1 == steps ? dst : buffers[step % 2].ptr;
        };
        const auto dtype = acl_payload_dtype(src);
        auto &pool = scratch->descriptors;
        void *input = src->mem_ptr;
        size_t step = 0;
        if (gather) {
            // Keep at most eight trailing axes in each disjoint dense slab.
            void *output = destination(step++);
            const int prefix = std::max(0, static_cast<int>(plan.shape.size()) - 8);
            const Dims slab(plan.shape.begin() + prefix, plan.shape.end());
            int64_t n = 1;
            for (auto d : slab) n *= d;
            for (int64_t row = 0; row < src->num / n; ++row) {
                int64_t offset = 0, index = row;
                for (int i = prefix - 1; i >= 0; --i) {
                    offset += (index % plan.shape[i]) * plan.strides[i];
                    index /= plan.shape[i];
                }
                int64_t remaining = span / width - offset;
                ScopedRecycledTensor x{&pool}, y{&pool};
                USER_CHECK(AcquireAclTensorLayout(pool, slab.data(), slab.size(), dtype,
                    plan.strides.data() + prefix, ACL_FORMAT_ND, &remaining, 1,
                    static_cast<char *>(input) + offset * width, &x.tensor) == ACL_SUCCESS
                    && AcquireAclTensor(pool, slab, static_cast<char *>(output) + row * n * width,
                        n * width, dtype, &y.tensor) == ACL_SUCCESS) << "ACL copy descriptor failed";
                ret = aclnnInplaceCopyGetWorkspaceSize(y.tensor, x.tensor, &workspaceSize, &executor);
                launch(ret, aclnnInplaceCopy, true);
            }
            input = output;
        }
        for (const auto &pass : plan.passes) {
            void *output = destination(step++);
            Dims result;
            for (auto axis : pass.axes) result.push_back(pass.shape[axis]);
            ScopedRecycledTensor x{&pool}, y{&pool};
            const int64_t storage = span / width;
            auto status = !plan.dense && !gather
                ? AcquireAclTensorLayout(pool, pass.shape.data(), pass.shape.size(), dtype,
                    plan.strides.data(), ACL_FORMAT_ND, &storage, 1, input, &x.tensor)
                : AcquireAclTensor(pool, pass.shape, input, bytes, dtype, &x.tensor);
            USER_CHECK(status == ACL_SUCCESS
                && AcquireAclTensor(pool, result, output, bytes, dtype, &y.tensor) == ACL_SUCCESS)
                << "ACL Permute descriptor failed";
            struct DimGuard {
                aclIntArray *dim;
                ~DimGuard() { if (dim) aclDestroyIntArray(dim); }
            } guard{aclCreateIntArray(pass.axes.data(), pass.axes.size())};
            USER_CHECK(guard.dim) << "ACL Permute axes creation failed";
            ret = aclnnPermuteGetWorkspaceSize(x.tensor, guard.dim, y.tensor, &workspaceSize, &executor);
            launch(ret, aclnnPermute, true);
            input = output;
        }
        return true;
    }

    bool acl_permute_into(Var *src, void *dst, int64_t bytes, const Dims &axes)
    {
        TransposeOpRunner runner;
        runner.add(src, true);
        return runner.permute(src, dst, bytes, axes);
    }

    bool acl_permute(Var *src, Var *out, const Dims &axes)
    {
        if (!src || !out || src->dtype() != out->dtype() || src->num != out->num
            || !valid_permute_storage(out) || !out->is_contiguous()) return false;
        const int rank = src->shape.size();
        if (out->shape.size() != rank || (!axes.empty() && static_cast<int>(axes.size()) != rank))
            return false;
        std::vector<bool> seen(rank, false);
        for (int i = 0; i < rank; ++i) {
            int64_t axis = axes.empty() ? i : axes[i];
            if (axis < 0) axis += rank;
            if (axis < 0 || axis >= rank || seen[axis] || src->shape[axis] != out->shape[i])
                return false;
            seen[axis] = true;
        }
        return acl_permute_into(src, out->mem_ptr, out->size, axes);
    }

    void TransposeOpRunner::executeOp(AclOpRegistry::const_iterator &)
    {
        checkPayloadTypes();
        auto attr = dynamic_cast<ReduceAttr *>(op_attr.get());
        USER_CHECK(attr && static_cast<int>(attr->axes.size()) == in_[0]->shape.size()
                   && acl_permute(in_[0], out_[0], attr->axes)) << "Invalid ACL transpose layout";
    }
}
