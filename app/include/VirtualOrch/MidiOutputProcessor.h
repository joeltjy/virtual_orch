#pragma once

#include "VirtualOrch/OutputProcessor.h"
#include "VirtualOrch/MusicTransformer.h"

enum MidiOutputType : uint8_t {
    VIRTUAL,
    HARDWARE
};

class MidiOutputProcessor : public OutputProcessor {
public:
    MidiOutputProcessor(MidiOutputType midiOutputType, const juce::String &midiOutputName);

    ~MidiOutputProcessor() override;

    void send(NoteOnEvent event) override;

    void send(NoteOffEvent event) override;

    void relayMidi(const juce::MidiMessage &midiMessage) override;

    void sendControl(int32_t channel, int32_t controller, int32_t value) override;

    void clear() override;

    void setExpression(int channel, int level) override;

private:
    std::array<int, 16> expressionLevels = [] {
        std::array<int, 16> levels{};
        levels.fill(127);
        return levels;
    }();
    MidiOutputType outputType;
    std::unique_ptr<juce::MidiOutput> midiOutput;
};
