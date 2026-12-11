//===- LoopInvariantCodeMotion.cpp - Code to perform loop fusion-----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements loop invariant code motion.
//
//===----------------------------------------------------------------------===//

#include "mlir/Transforms/Passes.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Allocator.h"

#define GEN_PASS_DEF_LOOPINVARIANTCODEMOTIONPASS
#define GEN_PASS_DEF_LOOPINVARIANTSUBSETHOISTINGPASS
#include "mlir/Transforms/Passes.h.inc"

using namespace mlir;

namespace {
/// Loop invariant code motion (LICM) pass.
struct LoopInvariantCodeMotion
    : public impl::LoopInvariantCodeMotionPassBase<LoopInvariantCodeMotion> {
  void runOnOperation() override;
};

struct LoopInvariantSubsetHoisting
    : public impl::LoopInvariantSubsetHoistingPassBase<
          LoopInvariantSubsetHoisting> {
  void runOnOperation() override;
};
} // namespace

void LoopInvariantCodeMotion::runOnOperation() {
  // Hoisting within an isolation boundary preserves the layout of its region
  // owners.
  llvm::SpecificBumpPtrAllocator<DataLayout> layouts;
  DenseMap<Operation *, const DataLayout *> layoutAt;
  auto getLayout = [&](Operation *op) -> const DataLayout * {
    SmallVector<Operation *> parents;
    const DataLayout *layout = nullptr;
    for (; op; op = op->getParentOp()) {
      // A cached null means there is no enclosing layout scope. Using find
      // lets us stop the walk on that cache hit too.
      if (auto it = layoutAt.find(op); it != layoutAt.end()) {
        layout = it->second;
        break;
      }
      if (auto local = DataLayout::at(op)) {
        layout = new (layouts.Allocate()) DataLayout(std::move(*local));
        layoutAt.try_emplace(op, layout);
        break;
      }
      // Siblings share their parent's layout. Cache only region owners along
      // the path, so a block of arithmetic ops needs just one cache entry.
      if (op->getNumRegions())
        parents.push_back(op);
    }
    for (Operation *parent : parents)
      layoutAt.try_emplace(parent, layout);
    return layout;
  };

  // Walk through all loops in a function in innermost-loop-first order. This
  // way, we first LICM from the inner loop, and place the ops in the outer
  // loop, which in turn can be further LICM'ed.
  getOperation()->walk([&](LoopLikeOpInterface loopLike) {
    moveLoopInvariantCode(loopLike, getLayout);
  });
}

void LoopInvariantSubsetHoisting::runOnOperation() {
  IRRewriter rewriter(getOperation()->getContext());
  // Walk through all loops in a function in innermost-loop-first order. This
  // way, we first hoist from the inner loop, and place the ops in the outer
  // loop, which in turn can be further hoisted from.
  getOperation()->walk([&](LoopLikeOpInterface loopLike) {
    (void)hoistLoopInvariantSubsets(rewriter, loopLike);
  });
}
