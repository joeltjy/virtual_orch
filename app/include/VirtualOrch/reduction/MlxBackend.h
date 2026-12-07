// MlxBackend.h developed by Bob Tianqi Wei
#pragma once

#include "StreamingKvCache.h"

namespace R66 { class Model; }
namespace StreamingKv {
auto loadMlxHarmony(const char *path) -> std::unique_ptr<R66::Model>;
auto loadMlxModel(const char *onnxPath, size_t expectedVocab) -> std::unique_ptr<Backend>;
}
