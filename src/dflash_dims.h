// The DFlash2 block drafter's shape constants, single-sourced here (plain: no CUDA), shared by the CUDA headers
// (kernels/dflash.cuh, and via common.h the rest of the engine) and the host-only logic (dflash_host.h, df_adapt.h).
// kInter (the drafter's MLP width) was in dflash_host.h, kChunk (prompt tokens per prefill pass) was in common.h.
#pragma once

constexpr int kDflHid = 5120, kDflNq = 32, kDflNkv = 8, kDflHd = 128, kDflLayers = 5, kDflTaps = 5;
constexpr int kDflBlock = 8, kDflDrafts = kDflBlock - 1, kDflWin = 2048, kDflTopK = 16, kDflRank = 256;
constexpr int kDflGs = 16, kDflG = kDflHid / kDflGs;  // conv groups
constexpr int kDflKp = 4 * kDflG;                    // kernel projection rows: [conv 2][tap 2][group]
constexpr int kDflRing = kDflWin + 64;               // context ring rows (> window + the rows of a step)
constexpr int kDflSplits = 32;                       // context splits of the drafter attention
constexpr int kDflMask = 248070;
constexpr int kInter = 17408;                        // the drafter's MLP width (dflash.cpp)
constexpr int kChunk = 2048;                         // prompt tokens per prefill forward pass (GEMM + flash-attention path)
