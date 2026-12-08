// SPDX-License-Identifier: Apache-2.0
// ink2_kernel_names.h - the kernels of ink2_kernels.inc by name, for the devices' tables.
// Plain: one form. Tiled: one per tile size TT (16, 12, 8, 4, 2, 1), named "kernel@TT".
#pragma once

#define INK2_PLAIN_KERNELS(X)                                                                                          \
    X(sspart) X(rms_act) X(ares_part) X(ares_wts) X(ares_mix) X(gate_cat) X(gate_mix) X(gate_fin) X(toact) X(qpost)    \
    X(relpost) X(relbias) X(sconv) X(hist_save) X(tail_save) X(hist_update) X(tapcopy) X(tapcopy_act) X(mixpart)       \
    X(mixapply) X(normrope_k) X(normrope_q) X(kvcopy) X(dblock_qk) X(dpv2) X(add2) X(silu_mul) X(dcat) X(mk_step)      \
    X(mk_gate) X(mk_max1) X(mk_max2) X(kvstore) X(sm_a) X(sm_b) X(sm_den) X(kv_gather) X(ogate) X(pv1) X(pv2)          \
    X(route_rank) X(route_wt) X(xcount) X(xprefix) X(xstart) X(xslot) X(pairs) X(rowgather) X(glu) X(combine)
#define INK2_TILED_KERNELS(X)                                                                                          \
    X(gemm) X(gemmc) X(gemm8) X(gemmc8) X(gsumt) X(attn_qk) X(xrows_nv) X(xrows_mx) X(xrows_nv_b) X(xrows_mx_b)

