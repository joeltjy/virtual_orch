#include <gtest/gtest.h>

#include <VirtualOrch/OrchestrationTransformer.h>

// The OT's grouping for the chord templates (Nov 30 2026): the notes it pulls, by onset and duration.

namespace {

auto note(int32_t onset, int32_t durCs, int32_t pitch) -> Token {
    return Token{onset, static_cast<int32_t>(Vocab::DurOffset) + durCs, static_cast<int32_t>(Vocab::NoteOffset) + pitch, 90};
}

auto sizes(const std::vector<std::vector<Token>> &groups) -> std::vector<size_t> {
    std::vector<size_t> out;
    for (const auto &g: groups)
        out.push_back(g.size());
    return out;
}

} // namespace

TEST(TemplateGrouping, SameOnsetAndDurationIsOneGroup) {
    const OrchestrationTransformer::TemplateGrouping g;
    const auto groups = OrchestrationTransformer::groupForTemplates({note(100, 50, 48), note(101, 52, 55), note(100, 48, 64)}, g);
    EXPECT_EQ(sizes(groups), (std::vector<size_t>{3}));
}

TEST(TemplateGrouping, DifferentDurationsAtOneOnsetSplit) {
    const OrchestrationTransformer::TemplateGrouping g; // within max(5 cs, 25%)
    const auto groups = OrchestrationTransformer::groupForTemplates({note(100, 200, 36), note(100, 20, 60), note(100, 22, 64)}, g);
    EXPECT_EQ(sizes(groups), (std::vector<size_t>{1, 2}));
}

TEST(TemplateGrouping, OnsetsFurtherApartSplit) {
    const OrchestrationTransformer::TemplateGrouping g; // within 2 cs of the group's first note
    const auto groups = OrchestrationTransformer::groupForTemplates({note(100, 50, 60), note(102, 50, 64), note(103, 50, 67)}, g);
    EXPECT_EQ(sizes(groups), (std::vector<size_t>{2, 1}));
}

TEST(TemplateGrouping, OrderedByOnset) {
    const OrchestrationTransformer::TemplateGrouping g;
    const auto groups = OrchestrationTransformer::groupForTemplates({note(300, 50, 60), note(100, 50, 64), note(100, 50, 67)}, g);
    ASSERT_EQ(groups.size(), 2U);
    EXPECT_EQ(groups[0].front().time, 100);
    EXPECT_EQ(groups[1].front().time, 300);
}
