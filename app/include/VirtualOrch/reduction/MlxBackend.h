// MlxBackend.h developed by Bob Tianqi Wei
#pragma once

#include "StreamingKvCache.h"

namespace StreamingKv {
auto loadMlxModel(const char *onnxPath, size_t expectedVocab) -> std::unique_ptr<Backend>;
}
