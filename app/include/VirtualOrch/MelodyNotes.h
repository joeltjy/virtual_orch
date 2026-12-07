#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_set>

/**
 * The reduction's output notes that are melody, by Token::noteId (Hybrid v1.6: model 1's melody instrument, model 2's
 * melody notes). The OT reads it through OrchestrationNote::sourceNoteId: a held melody note is exempt from the clash
 * release (Joel, Dec 6 2026: the release cut ~10% of model 1's melody notes). Bounded to the last kKeep ids.
 */
namespace MelodyNotes {

inline constexpr size_t kKeep = 8192;

namespace detail {
inline std::mutex mutex;
inline std::unordered_set<int32_t> ids;
inline std::deque<int32_t> order;
} // namespace detail

inline auto mark(int32_t noteId) -> void {
    if (noteId < 0)
        return;
    const std::lock_guard<std::mutex> lock(detail::mutex);
    if (! detail::ids.insert(noteId).second)
        return;
    detail::order.push_back(noteId);
    while (detail::order.size() > kKeep) {
        detail::ids.erase(detail::order.front());
        detail::order.pop_front();
    }
}

[[nodiscard]] inline auto is(int32_t noteId) -> bool {
    if (noteId < 0)
        return false;
    const std::lock_guard<std::mutex> lock(detail::mutex);
    return detail::ids.count(noteId) != 0;
}

inline auto clear() -> void {
    const std::lock_guard<std::mutex> lock(detail::mutex);
    detail::ids.clear();
    detail::order.clear();
}

} // namespace MelodyNotes
