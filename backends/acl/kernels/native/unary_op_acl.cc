#include <acl/acl.h>
#include "aclops/binary_op_acl.h"
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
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

#include "unary_op_acl.h"
#include "acl_fused_ascendc.h"
#include "aclops/transpose_op_acl.h"

namespace jittor
{
    UnaryOpRunner::UnaryOpRunner() : BaseOpRunner("unary")
    {
        use_nchw = false;
        is_group_op = true;
    }

    bool UnaryOpRunner::stridedHighRankCast() const
    {
        return name == "Cast" && in_[0]->shape.size() > 8
            && (!in_[0]->is_contiguous() || !out_[0]->is_contiguous());
    }

    static bool complex_components(const string &name, Var *x, Var *out)
    {
        return name == "Conj" || name == "Imag" || name == "AsImag"
            || (name == "Cast" && x->dtype() != out->dtype()
                && (x->dtype() == ns_complex64 || out->dtype() == ns_complex64));
    }

    static bool nonlinear(const string &name, Var *x)
    {
        return x->dtype() == ns_complex64
            && (name == "Exp" || name == "Abs" || name == "Sin" || name == "Cos");
    }

    void UnaryOpRunner::setupInputDesc()
    {
        if (complex_components(name, in_[0], out_[0]) || nonlinear(name, in_[0])) {
            inputTensors.resize(1, nullptr);
            outputTensors.resize(1, nullptr);
            return;
        }
        if (name == "Neg" && in_[0]->dtype() == ns_complex64) {
            inputTensors.resize(1, nullptr);
            outputTensors.resize(1, nullptr);
            if (!in_[0]->num && !out_[0]->num) return;
            USER_CHECK(acquire_complex_unary(scratch->descriptors, in_[0], out_[0],
                                             &inputTensors[0], &outputTensors[0]))
                << "Invalid ACL complex64 Neg layout";
            return;
        }
        payload_copy = name == "Cast" && in_[0]->dtype() == ns_complex64
            && out_[0]->dtype() == ns_complex64;
        if (payload_copy && stridedHighRankCast()) {
            USER_CHECK(acl_complex_layout(in_[0]) && acl_complex_layout(out_[0], true))
                << "Invalid ACL contiguous layout";
        }
        if (!stridedHighRankCast()) { BaseOpRunner::setupInputDesc(); return; }
        inputTensors.resize(1, nullptr);
    }

    void UnaryOpRunner::setupOutputDesc()
    {
        if (complex_components(name, in_[0], out_[0]) || nonlinear(name, in_[0])
            || (name == "Neg" && in_[0]->dtype() == ns_complex64)) return;
        if (!stridedHighRankCast()) { BaseOpRunner::setupOutputDesc(); return; }
        outputTensors.resize(1, nullptr);
    }

    void UnaryOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        if (name == "Neg" && in_[0]->dtype() == ns_complex64 && !in_[0]->num) return;
        auto *x = in_[0], *z = out_[0];
        if (nonlinear(name, x)) {
            USER_CHECK(acl_complex_pair(name, x, nullptr, z))
                << "ACL complex pair launch unavailable for" << name;
            return;
        }
        if (complex_components(name, x, z)) {
            USER_CHECK(x->shape == z->shape && acl_float_lane_layout(x, false, true)
                       && acl_float_lane_layout(z, true, true)) << "Invalid ACL component layout";
            if (!x->num) return;
            const auto a = reinterpret_cast<uintptr_t>(x->mem_ptr);
            const auto b = reinterpret_cast<uintptr_t>(z->mem_ptr);
            USER_CHECK(a <= b ? b-a >= uintptr_t(x->storage_span_bytes())
                              : a-b >= uintptr_t(z->storage_span_bytes()))
                << "Overlapping ACL component tensors";
            // Prefer exact sign-bit inversion, including signaling NaNs.
            if (name == "Conj" && acl_complex_pair(name, x, nullptr, z)) return;

            // Use stride-two float views for component casts and for Conj
            // without ccec. Each slab keeps its own physical strides.
            const bool flat = x->is_contiguous() && z->is_contiguous();
            const int rank = x->shape.size();
            const int prefix = flat ? 0 : std::max(0, rank - 8);
            int64_t slabs = 1;
            for (int i = 0; i < prefix; ++i) slabs *= x->shape[i];
            using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
            auto view = [&](Var *v, int lane, int64_t slab) {
                const int width = v->dsize() / sizeof(float);
                int64_t shape[8] = {v->num}, strides[8] = {width}, offset = lane;
                for (int i = prefix - 1; i >= 0; --i) {
                    offset += (slab % v->shape[i]) * v->storage_stride(i) * width;
                    slab /= v->shape[i];
                }
                int n = 1;
                if (!flat && rank) {
                    n = rank - prefix;
                    for (int i = 0; i < n; ++i) {
                        shape[i] = v->shape[prefix+i];
                        strides[i] = shape[i] == 1 ? width : width * v->storage_stride(prefix+i);
                    }
                }
                const int64_t span = v->storage_span_bytes() / sizeof(float);
                Tensor t(aclCreateTensor(shape, n, ACL_FLOAT, strides, offset, ACL_FORMAT_ND,
                                         &span, 1, v->mem_ptr), aclDestroyTensor);
                USER_CHECK(t) << "ACL component descriptor creation failed";
                return t;
            };
            for (int64_t slab = 0; slab < slabs; ++slab) {
                auto src = view(x, name == "Imag", slab);
                auto dst = view(z, name == "AsImag", slab);
                ret = aclnnInplaceCopyGetWorkspaceSize(dst.get(), src.get(), &workspaceSize, &executor);
                launch(ret, aclnnInplaceCopy, true);
                if (name == "Conj") {
                    auto imag = view(x, 1, slab);
                    auto neg = view(z, 1, slab);
                    ret = aclnnNegGetWorkspaceSize(imag.get(), neg.get(), &workspaceSize, &executor);
                    launch(ret, aclnnNeg, true);
                } else if (z->dtype() == ns_complex64) {
                    auto zero = view(z, name != "AsImag", slab);
                    ret = aclnnInplaceZeroGetWorkspaceSize(zero.get(), &workspaceSize, &executor);
                    launch(ret, aclnnInplaceZero, true);
                }
            }
            return;
        }
        if (stridedHighRankCast() && x->dtype() == z->dtype() && z->is_contiguous()) {
            USER_CHECK(acl_permute(x, z)) << "Invalid ACL high-rank contiguous layout";
            return;
        }
        auto execute = [&] {
            if (payload_copy) {
                if (!out_[0]->num) return;
                ret = aclnnInplaceCopyGetWorkspaceSize(outputTensors[0], inputTensors[0],
                                                       &workspaceSize, &executor);
                launch(ret, aclnnInplaceCopy, false);
                return;
            }
            AclWorkspaceArguments args;
            args.x = inputTensors[0];
            args.output = outputTensors[0];
            if (name == "Cast") args.dtype = get_dtype(out_[0]->dtype());
            ret = it->second.workspace(args, &workspaceSize, &executor);
            launch(ret, it->second.launcher(), false);
        };
        if (!stridedHighRankCast()) { execute(); return; }

        // CANN limits Cast to eight logical axes. Flattening a view would
        // discard its strides. Iterate its leading coordinates instead,
        // retaining the last eight axes and both operands' physical strides.
        // All chunks stay on the same device stream; no host tensor copy or
        // graph replay is involved. Dense high-rank tensors keep one launch.
        auto* input = in_[0];
        auto* output = out_[0];
        if (!input->num) return;
        const int prefix = input->shape.size() - 8;
        vector<int64_t> shape(8), input_strides(8), output_strides(8);
        int64_t elements = 1;
        for (int i = 0; i < 8; ++i) {
            shape[i] = input->shape[prefix + i];
            input_strides[i] = input->storage_stride(prefix + i);
            output_strides[i] = output->storage_stride(prefix + i);
            elements *= shape[i];
        }
        for (int64_t chunk = 0; chunk < input->num / elements; ++chunk) {
            int64_t remaining = chunk, input_offset = 0, output_offset = 0;
            for (int i = prefix - 1; i >= 0; --i) {
                auto coordinate = remaining % input->shape[i];
                remaining /= input->shape[i];
                input_offset += coordinate * input->storage_stride(i);
                output_offset += coordinate * output->storage_stride(i);
            }
            int64_t input_span = input->storage_span_bytes() / input->dsize() - input_offset;
            int64_t output_span = output->storage_span_bytes() / output->dsize() - output_offset;
            inputTensors[0] = aclCreateTensor(shape.data(), 8, payload_copy ? ACL_INT64 : get_dtype(input->dtype()),
                input_strides.data(), 0, aclFormat::ACL_FORMAT_ND, &input_span, 1,
                static_cast<char*>(input->mem_ptr) + input_offset * input->dsize());
            outputTensors[0] = aclCreateTensor(shape.data(), 8, payload_copy ? ACL_INT64 : get_dtype(output->dtype()),
                output_strides.data(), 0, aclFormat::ACL_FORMAT_ND, &output_span, 1,
                static_cast<char*>(output->mem_ptr) + output_offset * output->dsize());
            USER_CHECK(inputTensors[0] && outputTensors[0])
                << "ACL Cast could not describe a strided high-rank chunk";
            execute();
            cleanupDesc();
        }
    }
}
