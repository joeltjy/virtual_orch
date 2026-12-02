#pragma once

#include <JuceHeader.h>

#include <cstdint>
#include <optional>

#include "VirtualOrch/InstrumentConstants.h"
#include "VirtualOrch/LaunchpadLighting.h"
#include "VirtualOrch/ui/UiConstants.h"

/**
 * On-screen approximations of the Launchpad palette colours, so UI instrument colours
 * match the pads: strings yellow, woodwinds lime, brass orange, other mint.
 */
namespace InstrumentUiColours {

[[nodiscard]] inline auto fromPalette(uint8_t palette) -> juce::Colour {
    // Greys, and the dimmer shades of each hue (4k+2, 4k+3) as darker versions of 4k+1.
    if (palette == 1)
        return juce::Colour(0xff4a4a4a);
    if (palette == 2)
        return juce::Colour(0xff8a8a8a);
    if (palette >= 4 && palette < 64) {
        const int shade = (palette - 4) % 4;
        if (shade == 2 || shade == 3)
            return fromPalette(static_cast<uint8_t>(palette - shade + 1))
                .withMultipliedBrightness(shade == 2 ? 0.55f : 0.32f);
    }
    switch (palette) {
        case LaunchpadLighting::kWhite:
            return juce::Colour(0xffe8e8e8);
        case LaunchpadLighting::kRed:
            return juce::Colour(0xffe63b3b);
        case LaunchpadLighting::kOrange:
            return juce::Colour(0xffff8c1a);
        case LaunchpadLighting::kYellow:
            return juce::Colour(0xfff0c820);
        case LaunchpadLighting::kLime:
            return juce::Colour(0xff9be22e);
        case LaunchpadLighting::kGreen:
            return juce::Colour(0xff2ecf5a);
        case LaunchpadLighting::kMint:
            return juce::Colour(0xff2ed8a0);
        case LaunchpadLighting::kCyan:
            return juce::Colour(0xff2ee6e6);
        case LaunchpadLighting::kSky:
            return juce::Colour(0xff3fb4ff);
        case LaunchpadLighting::kBlue:
            return juce::Colour(0xff3b7cff);
        case LaunchpadLighting::kPurple:
            return juce::Colour(0xff8a5cff);
        case LaunchpadLighting::kMagenta:
            return juce::Colour(0xffd84fe0);
        case LaunchpadLighting::kPink:
            return juce::Colour(0xffff5c9a);
        case LaunchpadLighting::kOff:
        default:
            return juce::Colour(0xff1c1c1c);
    }
}

[[nodiscard]] inline auto forLocalInstrument(int32_t localId) -> juce::Colour {
    if (const auto family = LaunchpadLighting::familyForLocalInstrument(localId))
        return fromPalette(LaunchpadLighting::colourForFamily(*family));
    return juce::Colour(0xff9aa0a6);
}

[[nodiscard]] inline auto forActiveInstrument(int32_t localId) -> juce::Colour {
    if (localId < InstrumentConstants::kWoodwindLocalIdFirst)
        return UiConstants::stringsColour;
    if (localId <= InstrumentConstants::kWoodwindLocalIdLast)
        return UiConstants::woodwindsColour;
    if (localId <= InstrumentConstants::kBrassLocalIdLast)
        return UiConstants::brassColour;
    return UiConstants::percussionColour;
}

} // namespace InstrumentUiColours
