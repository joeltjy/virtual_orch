#include "VirtualOrch/widgets/ScoreWidget.h"

#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/UserSettings.h"
#include "VirtualOrch/ui/UiConstants.h"
#include "VirtualOrch/MusicToken.h"
#include "VirtualOrch/reduction/ReductionTransformer.h"
#include "VirtualOrchBinaryData.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace {

using namespace leadsheet;

const juce::Colour kInk{juce::Colours::lightgrey};
const juce::Colour kNowbar{0xff4fc3f7};

constexpr juce::juce_wchar kGClef = 0x1D11E;
constexpr juce::juce_wchar kFClef = 0x1D122;
constexpr juce::juce_wchar kBrace = 0x1D114;
constexpr juce::juce_wchar kSharp = 0x266F;
constexpr juce::juce_wchar kFlat = 0x266D;
constexpr juce::juce_wchar kNatural = 0x266E;
constexpr juce::juce_wchar kBlackHead = 0x1D158;
constexpr juce::juce_wchar kVoidHead = 0x1D157;
constexpr juce::juce_wchar kWholeNote = 0x1D15D;
constexpr juce::juce_wchar kQuarterRest = 0x1D13D;
constexpr juce::juce_wchar kEighthRest = 0x1D13E;
constexpr juce::juce_wchar kSixteenthRest = 0x1D13F;
constexpr juce::juce_wchar kThirtySecondRest = 0x1D140;

/** Key-signature positions (staff steps) on the treble staff; the bass staff is 14 steps lower. */
constexpr int kSharpSteps[7] = {45, 42, 46, 43, 40, 44, 41}; // F5 C5 G5 D5 A4 E5 B4
constexpr int kFlatSteps[7] = {41, 44, 40, 43, 39, 42, 38};  // B4 E5 A4 D5 G4 C5 F4

/** Staff steps of the top / bottom lines (C4 = 35). */
constexpr int kTrebleTopStep = 45, kTrebleBottomStep = 37, kBassTopStep = 33, kBassBottomStep = 25;

constexpr int32_t kFeedDelayCs = 15;   // notes reach the tracker this long after their onset (late arrivals)
constexpr int32_t kWindowCs = 3000;    // history read per frame; cuts are detected inside it
constexpr int32_t kClockJumpCs = 50;   // a backward jump larger than this restarts the run
constexpr int32_t kKeepRowsCs = 6000;  // heard notes kept for the key (30 s) and the grey heads
constexpr int32_t kLookAheadCs = 500;  // generated notes up to this far past the clock are tracked speculatively
constexpr float kNowbarAt = 0.6f;      // the nowbar's place in the strip (0.72 before the look-ahead): room ahead

auto musicTypeface() -> juce::Typeface::Ptr {
    static const auto typeface = juce::Typeface::createSystemTypefaceFor(
        VirtualOrchBinaryData::NotoMusicRegular_ttf,
        static_cast<size_t>(VirtualOrchBinaryData::NotoMusicRegular_ttfSize));
    return typeface;
}

auto isNoteToken(const Token &t) -> bool {
    return t.note >= static_cast<int32_t>(Vocab::NoteOffset) && t.note < static_cast<int32_t>(Vocab::Rest);
}

/** A stable id per generated note (noteId; onset and pitch for the rare token without one). */
auto keyOf(const Token &t) -> int32_t {
    return t.noteId >= 0 ? t.noteId : -1 - (t.time * 128 + t.getPitch()) % 1000000000;
}

} // namespace

// ============================================================================ LeadSheetView

LeadSheetView::LeadSheetView() : musicFont(musicTypeface()) {
    const auto outline = [&](juce::juce_wchar c) {
        juce::GlyphArrangement glyphs;
        glyphs.addLineOfText(musicFont.withHeight(100.0f), juce::String::charToString(c), 0.0f, 0.0f);
        juce::Path path;
        glyphs.createPath(path);
        path.applyTransform(juce::AffineTransform::scale(0.01f));
        return path;
    };
    sharpSign = outline(kSharp);
    flatSign = outline(kFlat);
    naturalSign = outline(kNatural);
    trebleClef = outline(kGClef);
    bassClef = outline(kFClef);
    brace = outline(kBrace);
    blackHead = outline(kBlackHead);
    halfHead = outline(kVoidHead);
    wholeHead = outline(kWholeNote);
    quarterRest = outline(kQuarterRest);
    eighthRest = outline(kEighthRest);
    sixteenthRest = outline(kSixteenthRest);
    thirtySecondRest = outline(kThirtySecondRest);
}

auto LeadSheetView::setFrame(std::optional<ViewState> nextState, Engraving nextEngraving) -> void {
    state = std::move(nextState);
    engraving = std::move(nextEngraving);
    repaint();
}

auto LeadSheetView::drawGlyph(juce::Graphics &g, const juce::Path &glyph, float height, float cx, float cy) -> void {
    const auto b = glyph.getBounds();
    if (b.getHeight() <= 0.0f)
        return;
    const float k = height / b.getHeight();
    g.fillPath(glyph, juce::AffineTransform::translation(-b.getCentreX(), -b.getCentreY()).scaled(k).translated(cx, cy));
}

auto LeadSheetView::drawAccidental(juce::Graphics &g, int accidental, float headLeftX, float cy, float s) -> void {
    // placed by the glyph's own outline (the font's boxes are not centred on the signs)
    const bool flat = accidental < 0;
    juce::Path sign = accidental < 0 ? flatSign : accidental == 0 ? naturalSign : sharpSign;
    sign.applyTransform(juce::AffineTransform::scale(s * 3.4f));
    const auto b = sign.getBounds();
    if (b.isEmpty())
        return;
    const float targetRight = headLeftX - s * 0.25f;
    const float dy = flat ? cy + s * 0.45f - b.getBottom() : cy - b.getCentreY();
    sign.applyTransform(juce::AffineTransform::translation(targetRight - b.getRight(), dy));
    g.fillPath(sign);
}

auto LeadSheetView::paint(juce::Graphics &g) -> void {
    WorkspaceWidget::clipContent(g, getLocalBounds());
    g.fillAll(UiConstants::pianoRollBackground);
    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    if (w < 60.0f || h < 40.0f)
        return;

    // Vertical layout in staff spaces s: two chord rows, room for ledgers and stems, treble, gap, bass.
    const float ts = textScale;
    const float rowPitch = 1.8f * ts;
    const float topPad = 0.6f + 1.3f * ts; // to the upper row's baseline
    const float trebleTopS = topPad + rowPitch + 3.8f;
    const float s = std::max(4.0f, h / (trebleTopS + 4.0f + 5.8f + 4.0f + 3.2f));
    const float upperBase = s * topPad, lowerBase = s * (topPad + rowPitch);
    const float trebleTop = s * trebleTopS;
    const float bassTop = trebleTop + s * 9.8f;
    const float systemBottom = bassTop + s * 4.0f;
    const auto yOf = [&](int step, bool bassStaff) {
        return bassStaff ? bassTop + static_cast<float>(kBassTopStep - step) * s * 0.5f
                         : trebleTop + static_cast<float>(kTrebleTopStep - step) * s * 0.5f;
    };

    const auto &ks = engraving.ks;
    const int fifths = ks.has_value() ? std::clamp(ks->fifths, -7, 7) : 0;
    const float clefGutter = s * 4.2f;
    const float sigW = fifths != 0 ? s * (0.4f + 1.0f * static_cast<float>(std::abs(fifths))) : 0.0f;
    const float gutter = clefGutter + sigW + s * 3.2f; // + the time signature
    const float pxb = 6.4f * s;                        // per beat
    const float nowX = gutter + (w - gutter) * kNowbarAt;
    const double nowTick = state.has_value() ? state->nowTick : 0.0;
    const auto headX = [&](double tick) {
        return nowX + static_cast<float>((tick - nowTick) / kTicksPerBeat) * pxb;
    };
    const float headOffset = 1.6f * s; // a bar line this far before its downbeat's head
    const auto barX = [&](int tick) { return headX(tick) - headOffset; };

    // Staves.
    g.setColour(kInk.withAlpha(0.55f));
    for (int i = 0; i < 5; ++i) {
        g.drawHorizontalLine(juce::roundToInt(trebleTop + s * static_cast<float>(i)), 1.0f, w);
        g.drawHorizontalLine(juce::roundToInt(bassTop + s * static_cast<float>(i)), 1.0f, w);
    }

    const float headW = 1.18f * s;
    const float stemLen = 3.5f * s;
    const float thin = std::max(1.0f, s * 0.12f);

    g.saveState();
    g.reduceClipRegion(juce::Rectangle<float>(gutter, 0.0f, w - gutter, h).toNearestInt());

    if (state.has_value()) {
        // Bar lines.
        g.setColour(kInk.withAlpha(0.75f));
        for (size_t bi = 0; bi < engraving.bars.size(); ++bi) {
            const auto &bar = engraving.bars[bi];
            g.fillRect(juce::Rectangle<float>(barX(bar.start) - thin * 0.5f, trebleTop, thin, systemBottom - trebleTop));
            if (bi + 1 == engraving.bars.size()) {
                const float x1 = barX(bar.start + bar.bpb * kTicksPerBeat);
                g.fillRect(juce::Rectangle<float>(x1 - thin * 0.5f, trebleTop, thin, systemBottom - trebleTop));
            }
        }

        // Notes, rests, stems, beams, flags, dots, tuplets.
        const auto stemX = [&](float x, int dir) { return dir > 0 ? x + headW * 0.5f - thin * 0.5f : x - headW * 0.5f + thin * 0.5f; };
        const auto drawVoice = [&](const EngravedBar &bar, const Voice &v, bool bassStaff) {
            const float midY = yOf(bassStaff ? 29 : 41, bassStaff);
            const auto onLine = [](int step) { return (step % 2) != 0; };
            // beam lines: y at a stem x
            struct BeamLine {
                float x0, y0, slope;
                int dir;
            };
            std::vector<BeamLine> beamLines;
            for (const auto &bm: v.beams) {
                const auto &a = v.notes[static_cast<size_t>(bm.first)];
                const auto &b = v.notes[static_cast<size_t>(bm.last)];
                const float xa = stemX(headX(a.tick), bm.stem), xb = stemX(headX(b.tick), bm.stem);
                const float ya = yOf(a.spelled.step(), bassStaff) - static_cast<float>(bm.stem) * stemLen;
                const float yb = yOf(b.spelled.step(), bassStaff) - static_cast<float>(bm.stem) * stemLen;
                const float dy = std::clamp(yb - ya, -s, s);
                const float slope = xb > xa ? dy / (xb - xa) : 0.0f;
                float shift = 0.0f; // every stem at least 2.8 spaces
                for (int i = bm.first; i <= bm.last; ++i) {
                    const auto &n = v.notes[static_cast<size_t>(i)];
                    const float x = stemX(headX(n.tick), bm.stem);
                    const float yBeam = ya + slope * (x - xa);
                    const float yHead = yOf(n.spelled.step(), bassStaff);
                    shift = bm.stem > 0 ? std::max(shift, yBeam - (yHead - 2.8f * s)) : std::max(shift, (yHead + 2.8f * s) - yBeam);
                }
                beamLines.push_back({xa, ya - static_cast<float>(bm.stem) * shift, slope, bm.stem});
            }
            const auto beamY = [&](int beam, float x) {
                const auto &bl = beamLines[static_cast<size_t>(beam)];
                return bl.y0 + bl.slope * (x - bl.x0);
            };
            for (const auto &n: v.notes) {
                const float x = n.wholeRest ? (barX(bar.start) + barX(bar.start + bar.bpb * kTicksPerBeat)) * 0.5f
                                            : headX(n.tick);
                if (x < gutter - 6.0f * s || x > w + 6.0f * s)
                    continue;
                g.setColour(kInk);
                if (n.rest) {
                    if (n.wholeRest || n.value == NoteValue::Whole) { // hangs from the 2nd line from the top
                        const float y = yOf(bassStaff ? 31 : 43, bassStaff);
                        g.fillRect(juce::Rectangle<float>(x - 0.6f * s, y, 1.2f * s, 0.5f * s));
                    } else if (n.value == NoteValue::Half) { // sits on the middle line
                        g.fillRect(juce::Rectangle<float>(x - 0.6f * s, midY - 0.5f * s, 1.2f * s, 0.5f * s));
                    } else {
                        const juce::Path *glyph = n.value == NoteValue::Quarter ? &quarterRest
                                                  : n.value == NoteValue::Eighth ? &eighthRest
                                                  : n.value == NoteValue::Sixteenth ? &sixteenthRest
                                                                                : &thirtySecondRest;
                        const float hgt = n.value == NoteValue::Quarter ? 3.0f : n.value == NoteValue::Eighth ? 1.85f
                                          : n.value == NoteValue::Sixteenth ? 2.8f : 3.8f;
                        drawGlyph(g, *glyph, hgt * s, x, midY + (n.value == NoteValue::Sixteenth ? 0.5f * s : 0.0f));
                    }
                    if (n.dots > 0)
                        g.fillEllipse(x + 1.0f * s, midY - 0.7f * s, 0.36f * s, 0.36f * s);
                    continue;
                }
                const int step = n.spelled.step();
                const float y = yOf(step, bassStaff);
                // ledger lines
                const int top = bassStaff ? kBassTopStep : kTrebleTopStep, bottom = bassStaff ? kBassBottomStep : kTrebleBottomStep;
                g.setColour(kInk.withAlpha(0.8f));
                for (int ls = bottom - 2; ls >= step; ls -= 2)
                    g.fillRect(juce::Rectangle<float>(x - 0.95f * s, yOf(ls, bassStaff) - thin * 0.5f, 1.9f * s, thin));
                for (int ls = top + 2; ls <= step; ls += 2)
                    g.fillRect(juce::Rectangle<float>(x - 0.95f * s, yOf(ls, bassStaff) - thin * 0.5f, 1.9f * s, thin));
                g.setColour(kInk);
                const juce::Path &head = n.value == NoteValue::Whole ? wholeHead : n.value == NoteValue::Half ? halfHead : blackHead;
                drawGlyph(g, head, (n.value == NoteValue::Whole ? 1.04f : 1.08f) * s, x, y);
                if (n.accidental.has_value())
                    drawAccidental(g, *n.accidental, x - headW * 0.5f, y, s);
                for (int d = 0; d < n.dots; ++d)
                    g.fillEllipse(x + headW * 0.5f + (0.45f + 0.6f * static_cast<float>(d)) * s - 0.18f * s,
                                  y - (onLine(step) ? 0.5f * s : 0.0f) - 0.18f * s, 0.36f * s, 0.36f * s);
                if (n.stem == 0)
                    continue;
                const float sx = stemX(x, n.stem);
                if (n.beam >= 0) {
                    g.drawLine(sx, y, sx, beamY(n.beam, sx), thin);
                    continue;
                }
                const float len = std::max(stemLen, std::abs(y - midY));
                const float tipY = y - static_cast<float>(n.stem) * len;
                g.drawLine(sx, y, sx, tipY, thin);
                const int nFlags = n.value == NoteValue::Eighth ? 1 : n.value == NoteValue::Sixteenth ? 2 : n.value == NoteValue::ThirtySecond ? 3 : 0;
                for (int f = 0; f < nFlags; ++f) {
                    const float fy = tipY + static_cast<float>(n.stem) * 0.8f * s * static_cast<float>(f);
                    const float dir = static_cast<float>(n.stem); // up stem: flag hangs down
                    juce::Path flag;
                    flag.startNewSubPath(sx, fy);
                    flag.cubicTo(sx + 0.2f * s, fy + dir * 1.0f * s, sx + 1.3f * s, fy + dir * 1.3f * s, sx + 1.0f * s, fy + dir * 2.6f * s);
                    flag.cubicTo(sx + 1.1f * s, fy + dir * 1.6f * s, sx + 0.2f * s, fy + dir * 1.4f * s, sx, fy + dir * 0.8f * s);
                    flag.closeSubPath();
                    g.fillPath(flag);
                }
            }
            // beams: the primary for the group, the 16th / 32nd levels over runs (a stub for a lone note)
            for (size_t bi = 0; bi < v.beams.size(); ++bi) {
                const auto &bm = v.beams[bi];
                const auto &bl = beamLines[bi];
                const float thick = 0.5f * s;
                const auto beamQuad = [&](float xa, float xb, int level) {
                    const float off = static_cast<float>(bl.dir) * 0.75f * s * static_cast<float>(level);
                    const float ya = beamY(static_cast<int>(bi), xa) + off, yb = beamY(static_cast<int>(bi), xb) + off;
                    const float t = static_cast<float>(bl.dir) * thick;
                    juce::Path p;
                    p.startNewSubPath(xa, ya);
                    p.lineTo(xb, yb);
                    p.lineTo(xb, yb + t);
                    p.lineTo(xa, ya + t);
                    p.closeSubPath();
                    g.fillPath(p);
                };
                const auto sxOf = [&](int i) { return stemX(headX(v.notes[static_cast<size_t>(i)].tick), bm.stem); };
                beamQuad(sxOf(bm.first), sxOf(bm.last), 0);
                for (int level = 1; level <= 2; ++level) {
                    const int need = level == 1 ? 16 : 32;
                    int i = bm.first;
                    while (i <= bm.last) {
                        if (static_cast<int>(v.notes[static_cast<size_t>(i)].value) < need) {
                            ++i;
                            continue;
                        }
                        int j = i;
                        while (j + 1 <= bm.last && static_cast<int>(v.notes[static_cast<size_t>(j + 1)].value) >= need)
                            ++j;
                        if (j > i)
                            beamQuad(sxOf(i), sxOf(j), level);
                        else if (i == bm.first)
                            beamQuad(sxOf(i), sxOf(i) + 1.1f * s, level);
                        else
                            beamQuad(sxOf(i) - 1.1f * s, sxOf(i), level);
                        i = j + 1;
                    }
                }
            }
            // triplets: "3", with a bracket when not under one beam
            const auto tupletFont = juce::Font(1.4f * s, juce::Font::bold | juce::Font::italic);
            for (const auto &tp: v.tuplets) {
                const auto &a = v.notes[static_cast<size_t>(tp.first)];
                const auto &b = v.notes[static_cast<size_t>(tp.last)];
                const float xa = headX(a.tick) - headW * 0.5f, xb = headX(b.tick) + headW * 0.5f;
                int dir = 0;
                for (int i = tp.first; i <= tp.last && dir == 0; ++i)
                    dir = v.notes[static_cast<size_t>(i)].stem;
                if (dir == 0)
                    dir = 1;
                float edge = dir > 0 ? 1e9f : -1e9f;
                for (int i = tp.first; i <= tp.last; ++i) {
                    const auto &n = v.notes[static_cast<size_t>(i)];
                    const float y = n.rest ? midY : yOf(n.spelled.step(), bassStaff);
                    float tip = y;
                    if (! n.rest && n.stem != 0)
                        tip = n.beam >= 0 ? beamY(n.beam, stemX(headX(n.tick), n.stem)) : y - static_cast<float>(n.stem) * stemLen;
                    edge = dir > 0 ? std::min({edge, tip, y - s}) : std::max({edge, tip, y + s});
                }
                const float ty = dir > 0 ? edge - 1.0f * s : edge + 1.0f * s;
                const float cx = (xa + xb) * 0.5f;
                g.setFont(tupletFont);
                g.drawText("3", juce::Rectangle<float>(cx - s, ty - 0.8f * s, 2.0f * s, 1.6f * s), juce::Justification::centred, false);
                if (! tp.beamed) {
                    const float hook = static_cast<float>(dir) * 0.5f * s;
                    g.drawLine(xa, ty + hook, xa, ty, thin);
                    g.drawLine(xa, ty, cx - 0.8f * s, ty, thin);
                    g.drawLine(cx + 0.8f * s, ty, xb, ty, thin);
                    g.drawLine(xb, ty, xb, ty + hook, thin);
                }
            }
        };
        for (const auto &bar: engraving.bars) {
            if (! bar.hasNotes)
                continue;
            if (barX(bar.start + bar.bpb * kTicksPerBeat) < gutter - 8.0f * s || barX(bar.start) > w + 8.0f * s)
                continue;
            drawVoice(bar, bar.treble, false);
            drawVoice(bar, bar.bass, true);
        }

        // Ties: on the side away from the stem.
        const auto noteAt = [&](const NoteRef &r) -> const EngravedNote & {
            const auto &bar = engraving.bars[static_cast<size_t>(r.bar)];
            return (r.staff == 0 ? bar.treble : bar.bass).notes[static_cast<size_t>(r.index)];
        };
        g.setColour(kInk);
        for (const auto &t: engraving.ties) {
            const auto &a = noteAt(t.from);
            const auto &b = noteAt(t.to);
            const bool bassStaff = t.from.staff == 1;
            const float xa = headX(a.tick) + headW * 0.55f, xb = headX(b.tick) - headW * 0.55f;
            if (xb < gutter || xa > w)
                continue;
            const float dir = a.stem < 0 ? -1.0f : 1.0f; // +1: below
            const float y = yOf(a.spelled.step(), bassStaff) + dir * 0.6f * s;
            const float bulge = dir * std::min(1.0f * s, 0.25f * (xb - xa) + 0.3f * s);
            juce::Path p;
            p.startNewSubPath(xa, y);
            p.quadraticTo((xa + xb) * 0.5f, y + bulge * 1.6f, xb, y);
            p.quadraticTo((xa + xb) * 0.5f, y + bulge * 1.25f, xa, y);
            p.closeSubPath();
            g.fillPath(p);
        }

        // Chord symbols: at their note when there is room, the lower row first, then the upper; when neither
        // row is free, the row that frees up first, just past its last symbol.
        const auto nameFont = juce::Font(s * 1.3f * ts, juce::Font::bold);
        g.setFont(nameFont);
        float rowEnd[2] = {-1.0e9f, -1.0e9f};
        const float rowY[2] = {lowerBase, upperBase};
        const float gap = 0.6f * s;
        for (const auto &sym: engraving.symbols) {
            const auto &n = noteAt(sym.at);
            float xx = (n.wholeRest ? barX(engraving.bars[static_cast<size_t>(sym.at.bar)].start) + headOffset : headX(n.tick))
                       - headW * 0.5f - 0.2f * s;
            int r = xx >= rowEnd[0] + gap ? 0 : xx >= rowEnd[1] + gap ? 1 : -1;
            if (r < 0) {
                r = rowEnd[0] <= rowEnd[1] ? 0 : 1;
                xx = rowEnd[r] + gap;
            }
            const auto text = juce::String::fromUTF8(sym.name.c_str());
            const float tw = UiConstants::measureTextWidth(nameFont, text);
            if (xx + tw > gutter && xx < w)
                g.drawSingleLineText(text, juce::roundToInt(xx), juce::roundToInt(rowY[r]));
            rowEnd[r] = xx + tw;
        }

        // Heard, not yet placed: grey heads at their extrapolated beat.
        g.setColour(kInk.withAlpha(0.38f));
        for (const auto &pv: engraving.prov) {
            const float x = headX(pv.tick);
            if (x < gutter - s || x > w + s)
                continue;
            juce::Path head;
            head.addEllipse(-0.6f * s, -0.42f * s, 1.2f * s, 0.84f * s);
            head.applyTransform(juce::AffineTransform::rotation(-0.35f).translated(x, yOf(pv.step, pv.bassStaff)));
            g.fillPath(head);
        }
    }
    g.restoreState();

    // The gutter: brace, clefs, key signature and time signature stay at the left edge.
    g.setColour(UiConstants::pianoRollBackground);
    g.fillRect(juce::Rectangle<float>(0.0f, 0.0f, gutter, h));
    g.setColour(kInk.withAlpha(0.55f));
    const float sysX = 1.3f * s;
    for (int i = 0; i < 5; ++i) {
        g.drawHorizontalLine(juce::roundToInt(trebleTop + s * static_cast<float>(i)), sysX, gutter);
        g.drawHorizontalLine(juce::roundToInt(bassTop + s * static_cast<float>(i)), sysX, gutter);
    }
    g.setColour(kInk);
    g.fillRect(juce::Rectangle<float>(sysX - thin * 0.5f, trebleTop, thin, systemBottom - trebleTop));
    {
        const auto b = brace.getBounds();
        if (b.getHeight() > 0.0f) {
            const float k = (systemBottom - trebleTop) / b.getHeight();
            g.fillPath(brace, juce::AffineTransform::translation(-b.getRight(), -b.getY()).scaled(k).translated(sysX - 0.25f * s, trebleTop));
        }
    }
    const auto drawClef = [&](const juce::Path &clef, float topY, float inkHeight) {
        const auto b = clef.getBounds();
        if (b.getHeight() <= 0.0f)
            return;
        const float k = inkHeight / b.getHeight();
        g.fillPath(clef, juce::AffineTransform::translation(-b.getX(), -b.getY()).scaled(k).translated(sysX + 0.5f * s, topY));
    };
    drawClef(trebleClef, trebleTop + s * 3.0f - s * 4.4f, s * 7.0f); // G line: 2nd from the bottom
    drawClef(bassClef, bassTop + s * 1.0f - s * 1.02f, s * 3.65f);    // F line: 2nd from the top
    for (int i = 0; i < std::abs(fifths); ++i) {
        const int trebleStep = fifths > 0 ? kSharpSteps[i] : kFlatSteps[i];
        const float x = clefGutter + s * (1.1f + 1.0f * static_cast<float>(i));
        drawAccidental(g, fifths > 0 ? 1 : -1, x, yOf(trebleStep, false), s);
        drawAccidental(g, fifths > 0 ? 1 : -1, x, yOf(trebleStep - 14, true), s);
    }
    if (state.has_value()) {
        const auto digitFont = juce::Font(2.6f * s, juce::Font::bold);
        g.setFont(digitFont);
        const float tx = clefGutter + sigW + 0.3f * s;
        const auto num = juce::String(engraving.beatsPerBar);
        for (const float staffTop: {trebleTop, bassTop}) {
            g.drawText(num, juce::Rectangle<float>(tx, staffTop - 0.2f * s, 2.4f * s, 2.4f * s), juce::Justification::centred, false);
            g.drawText("4", juce::Rectangle<float>(tx, staffTop + 1.8f * s, 2.4f * s, 2.4f * s), juce::Justification::centred, false);
        }
    }

    // Past the nowbar: generated, not heard yet; it may still be regenerated (the look-ahead), so it is drawn faded.
    g.setColour(UiConstants::pianoRollBackground.withAlpha(0.45f));
    g.fillRect(juce::Rectangle<float>(nowX, 0.0f, w - nowX, h));

    // Nowbar.
    g.setColour(kNowbar.withAlpha(0.85f));
    g.fillRect(juce::Rectangle<float>(nowX - 1.0f, trebleTop - s * 3.0f, 2.0f, systemBottom + s * 2.0f - (trebleTop - s * 3.0f)));

    // Status: before two beats, and while the bars are provisional.
    g.setColour(kInk.withAlpha(0.5f));
    g.setFont(juce::Font(std::max(10.0f, s * 1.0f * ts)));
    const auto note = ! state.has_value() ? juce::String("Listening: the lead sheet starts once two beats are found")
                      : state->provisional ? juce::String("Bars provisional (4/4 from the first beat) until the meter is decided")
                                           : juce::String();
    if (note.isNotEmpty())
        g.drawText(note, juce::Rectangle<float>(gutter + s, h - 1.6f * s * ts, w - gutter - 2.0f * s, 1.5f * s * ts),
                   juce::Justification::centredLeft, true);
    if (lookAhead.has_value()) {
        const auto fmt = [](double v) { return (v >= 0 ? "+" : "") + juce::String(v, 1) + " s"; };
        g.drawText("look-ahead " + fmt(lookAhead->first) + " · committed to " + fmt(lookAhead->second),
                   juce::Rectangle<float>(gutter + s, h - 1.6f * s * ts, w - gutter - 2.0f * s, 1.5f * s * ts),
                   juce::Justification::centredRight, true);
    }
}

// ============================================================================ ScoreWidget

ScoreWidget::ScoreWidget(AppSession &sessionIn)
    : WorkspaceWidget(UiConstants::workspaceScoreTitle, UiConstants::workspaceWidgetTypeScore),
      session(sessionIn) {
    getContentComponent().addAndMakeVisible(view);
    // the key signature is a saved setting (UserSettings, also in the Settings widget); off: C major spelling
    keySignatureToggle.setToggleState(UserSettings::showKeySignature(), juce::dontSendNotification);
    keySignatureToggle.onClick = [this] {
        UserSettings::setShowKeySignature(keySignatureToggle.getToggleState());
        session.saveUserSettings();
    };
    getContentComponent().addAndMakeVisible(keySignatureToggle);
    // the modes the viewer is shown in (Joel, Dec 6 2026): Jam / Step-in x continuation / simultaneous, Accompaniment
    modesButton.setTooltip("The modes the score viewer is shown in");
    modesButton.onClick = [this] {
        juce::PopupMenu menu;
        const int bits = UserSettings::scoreViewerModes();
        const std::pair<int, const char *> items[] = {{UserSettings::JamCont, "Jam - continuation"},
                                                      {UserSettings::JamSimul, "Jam - simultaneous"},
                                                      {UserSettings::StepInCont, "Step-in - continuation"},
                                                      {UserSettings::StepInSimul, "Step-in - simultaneous"},
                                                      {UserSettings::Accom, "Accompaniment"}};
        for (const auto &[bit, label]: items)
            menu.addItem(bit, label, true, (bits & bit) != 0);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&modesButton), [this](int bit) {
            if (bit <= 0)
                return;
            UserSettings::setScoreViewerModes(UserSettings::scoreViewerModes() ^ bit);
            session.saveUserSettings();
        });
    };
    getContentComponent().addAndMakeVisible(modesButton);
    offLabel.setJustificationType(juce::Justification::centred);
    offLabel.setColour(juce::Label::textColourId, juce::Colours::grey);
    getContentComponent().addChildComponent(offLabel);
    startTimerHz(30);
}

ScoreWidget::~ScoreWidget() {
    stopTimer();
}

auto ScoreWidget::resized() -> void {
    WorkspaceWidget::resized();
    const auto area = getContentComponent().getLocalBounds();
    view.setBounds(area);
    keySignatureToggle.setBounds(area.getRight() - 130, area.getY() + 2, 126, 22);
    keySignatureToggle.toFront(false);
    modesButton.setBounds(area.getRight() - 222, area.getY() + 2, 86, 22);
    modesButton.toFront(false);
    offLabel.setBounds(area);
}

auto ScoreWidget::resetRun() -> void {
    runner.reset();
    keyTimeline.reset();
    fed.clear();
    fedOrder.clear();
    open.clear();
    rows.clear();
    rowIndex.clear();
    originCs.reset();
    lastEndCs = 0;
    staleOk = false;
    lastFuture.clear();
    lastFutureHorizon = -1.0;
    keyChanges.clear();
    sentKey.reset();
    runner.setFuture({}, 0.0); // the look-ahead belongs to the old run
}

auto ScoreWidget::replayWithout(const std::vector<int32_t> &cut) -> void {
    const std::unordered_set<int32_t> gone(cut.begin(), cut.end());
    for (const auto id: cut)
        fed.erase(id);
    std::erase_if(fedOrder, [&](int32_t id) { return gone.count(id) > 0; });
    std::erase_if(open, [&](int32_t id) { return gone.count(id) > 0; });
    std::erase_if(rows, [&](const NoteRow &r) { return gone.count(static_cast<int32_t>(r.id)) > 0; });
    rowIndex.clear();
    for (size_t i = 0; i < rows.size(); ++i)
        rowIndex[static_cast<int32_t>(rows[i].id)] = i;
    runner.reset();
    keyTimeline.reset();
    staleOk = true;
    if (! originCs.has_value())
        return;
    const int32_t origin = *originCs;
    for (const auto &[at, k]: keyChanges) // in time order with the notes (the feeder sorts)
        runner.setKey(at, k);
    for (const auto id: fedOrder) {
        const auto &f = fed.at(id);
        runner.noteOn(id, (f.onsetCs - origin) / 100.0, f.pitch, f.velocity);
        if (f.released)
            runner.noteOff(id, (f.onsetCs + f.durCs - origin) / 100.0);
    }
}

auto ScoreWidget::currentViewerMode() const -> std::pair<int, juce::String> {
    const auto mode = session.orchestrationTransformer.getMode();
    if (mode == OrchestrationMode::Accompaniment)
        return {UserSettings::Accom, "Accompaniment"};
    const bool simul = session.outputPlayback.isSimultaneousModelActive();
    if (mode == OrchestrationMode::Edit)
        return simul ? std::pair<int, juce::String>{UserSettings::StepInSimul, "Step-in, simultaneous"}
                     : std::pair<int, juce::String>{UserSettings::StepInCont, "Step-in, continuation"};
    return simul ? std::pair<int, juce::String>{UserSettings::JamSimul, "Jam, simultaneous"}
                 : std::pair<int, juce::String>{UserSettings::JamCont, "Jam, continuation"};
}

auto ScoreWidget::timerCallback() -> void {
    {
        // shown only in the chosen modes; the tracking below goes on either way
        const auto [bit, label] = currentViewerMode();
        const bool on = (UserSettings::scoreViewerModes() & bit) != 0;
        if (view.isVisible() != on)
            view.setVisible(on);
        offLabel.setText("Score viewer off in " + label + " (Show in...)", juce::dontSendNotification);
        if (offLabel.isVisible() == on)
            offLabel.setVisible(! on);
    }
    // follow the saved setting when it changes elsewhere (the Settings widget)
    if (keySignatureToggle.getToggleState() != UserSettings::showKeySignature())
        keySignatureToggle.setToggleState(UserSettings::showKeySignature(), juce::dontSendNotification);

    const auto now = static_cast<int32_t>(session.clock.getTime());
    auto &red = session.activeReduction();
    if (&red != reduction || (lastNowCs != INT32_MIN && now < lastNowCs - kClockJumpCs)) {
        reduction = &red;
        resetRun(); // the new run starts from the notes of the last kWindowCs
    }
    lastNowCs = now;

    std::vector<Token> history = red.getOutputHistorySince(now - kWindowCs);
    std::erase_if(history, [](const Token &t) { return ! isNoteToken(t); });
    std::stable_sort(history.begin(), history.end(), [](const Token &a, const Token &b) {
        return a.time != b.time ? a.time < b.time : a.getPitch() < b.getPitch();
    });
    if (! fedOrder.empty()) {
        // a cut of notes already handed to the tracker (their onset lies after the cut time)
        int32_t windowFrom = now;
        std::unordered_set<int32_t> present;
        for (const auto &t: history) {
            windowFrom = std::min(windowFrom, t.time);
            present.insert(keyOf(t));
        }
        const int32_t checkFrom = std::max(now - kWindowCs + 1, windowFrom);
        std::vector<int32_t> cut;
        for (auto it = fedOrder.rbegin(); it != fedOrder.rend(); ++it) {
            const auto &f = fed.at(*it);
            if (f.onsetCs < checkFrom)
                break;
            if (present.count(*it) == 0)
                cut.push_back(*it);
        }
        if (! cut.empty())
            replayWithout(cut);
    }

    const int32_t feedCs = now - kFeedDelayCs;
    if (! originCs.has_value()) {
        for (const auto &t: history)
            if (t.time <= feedCs) {
                originCs = t.time - 100;
                break;
            }
    }
    if (originCs.has_value()) {
        const int32_t origin = *originCs;
        bool unsorted = false;
        for (const auto &t: history) {
            if (t.time > now)
                break;
            const int32_t id = keyOf(t);
            const int32_t dur = std::max(1, t.getRealDuration());
            // heard: the key and the grey heads
            if (const auto it = rowIndex.find(id); it != rowIndex.end()) {
                rows[it->second].durCs = dur;
            } else if (t.time >= origin) {
                if (! rows.empty() && (rows.back().onsetCs > t.time - origin
                                       || (rows.back().onsetCs == t.time - origin && rows.back().pitch > t.getPitch())))
                    unsorted = true;
                rowIndex[id] = rows.size();
                rows.push_back({id, t.time - origin, dur, t.getPitch()});
            }
            lastEndCs = std::max(lastEndCs, t.time - origin + dur);
            // the tracker: onsets once they are kFeedDelayCs old, releases once their end is
            if (t.time > feedCs || t.time < origin)
                continue;
            auto [it, inserted] = fed.try_emplace(id, Fed{t.time, dur, t.getPitch(), t.velocity, false});
            if (inserted) {
                fedOrder.push_back(id);
                open.push_back(id);
                runner.noteOn(id, (t.time - origin) / 100.0, t.getPitch(), t.velocity);
            } else if (! it->second.released) {
                it->second.durCs = dur; // the reduction may still change a held note's length
            }
        }
        std::erase_if(open, [&](int32_t id) {
            auto &f = fed.at(id);
            if (f.onsetCs + f.durCs > feedCs)
                return false;
            runner.noteOff(id, (f.onsetCs + f.durCs - origin) / 100.0);
            f.released = true;
            return true;
        });
        runner.advanceTo((feedCs - origin) / 100.0);
        // the look-ahead: generated notes not handed over as heard yet, up to kLookAheadCs past the clock. The runner
        // tracks them on a copy of the heard tracker; a cut or a regenerated note only changes this list.
        std::vector<leadsheet::LeadSheetRunner::FutureNote> future;
        double horizon = 0.0;
        for (const auto &t: history) {
            if (t.time <= feedCs || t.time < origin)
                continue;
            if (t.time > now + kLookAheadCs)
                break;
            const double on = (t.time - origin) / 100.0;
            future.push_back({keyOf(t), on, on + std::max(1, t.getRealDuration()) / 100.0, t.getPitch(), t.velocity});
            horizon = std::max(horizon, on);
        }
        // notes handed over and still sounding: the look-ahead takes their planned release. Without it they were held
        // to the horizon there, and the melody and chords at the nowbar were redrawn as the horizon moved (Dec 6 2026).
        if (! future.empty())
            for (const auto id: open) {
                const auto &f = fed.at(id);
                future.push_back({id, (f.onsetCs - origin) / 100.0, (f.onsetCs + std::max(1, f.durCs) - origin) / 100.0,
                                  f.pitch, f.velocity, true});
            }
        const auto same = [](const leadsheet::LeadSheetRunner::FutureNote &a, const leadsheet::LeadSheetRunner::FutureNote &b) {
            return a.id == b.id && a.on == b.on && a.off == b.off && a.pitch == b.pitch && a.velocity == b.velocity
                   && a.heldOnly == b.heldOnly;
        };
        if (horizon != lastFutureHorizon || future.size() != lastFuture.size()
            || ! std::equal(future.begin(), future.end(), lastFuture.begin(), same)) {
            lastFuture = future;
            lastFutureHorizon = horizon;
            runner.setFuture(std::move(future), horizon);
        }
        // keep the last kKeepRowsCs of heard notes, sorted by (onset, pitch)
        const int32_t keepFrom = now - origin - kKeepRowsCs;
        if (unsorted || (! rows.empty() && rows.front().onsetCs < keepFrom - 500)) {
            std::erase_if(rows, [&](const NoteRow &r) { return r.onsetCs < keepFrom; });
            std::stable_sort(rows.begin(), rows.end(), [](const NoteRow &a, const NoteRow &b) {
                return a.onsetCs != b.onsetCs ? a.onsetCs < b.onsetCs : a.pitch < b.pitch;
            });
            rowIndex.clear();
            for (size_t i = 0; i < rows.size(); ++i)
                rowIndex[static_cast<int32_t>(rows[i].id)] = i;
        }
        if (! rows.empty())
            keyTimeline.update(rows, rows.front().onsetCs, lastEndCs, now - origin);
        // the chords are named in the estimated key from here on (Dec 6 2026), whether or not it is shown
        std::optional<leadsheet::chords::KeyContext> chordKey;
        if (const auto &k = keyTimeline.current(); k.has_value())
            chordKey = leadsheet::chords::KeyContext{k->tonic, k->minor};
        const auto sameKey = [](const std::optional<leadsheet::chords::KeyContext> &a,
                                const std::optional<leadsheet::chords::KeyContext> &b) {
            return a.has_value() == b.has_value() && (! a.has_value() || (a->tonic == b->tonic && a->minor == b->minor));
        };
        if (! sameKey(chordKey, sentKey)) {
            const double at = (feedCs - origin) / 100.0;
            runner.setKey(at, chordKey);
            keyChanges.emplace_back(at, chordKey);
            sentKey = chordKey;
        }
    }

    std::optional<ViewState> st;
    const auto [snap, snapHorizonS] = runner.snapshotWithHorizon();
    if (snap != nullptr && originCs.has_value() && (staleOk || runner.isCurrent())) {
        const std::optional<Key> key = UserSettings::showKeySignature() ? keyTimeline.current() : std::nullopt;
        const double clock = static_cast<double>(now - *originCs);
        const double horizonCs = snapHorizonS * 100.0;
        if (horizonCs > clock) {
            // a speculative run: what it committed up to its horizon, the generated notes up to there as grey heads
            std::vector<NoteRow> ahead = rows;
            for (const auto &f: lastFuture)
                if (! f.heldOnly && f.on * 100.0 > clock && f.on * 100.0 <= horizonCs)
                    ahead.push_back({f.id, static_cast<int32_t>(std::lround(f.on * 100.0)),
                                     static_cast<int32_t>(std::lround((f.off - f.on) * 100.0)), f.pitch});
            std::stable_sort(ahead.begin(), ahead.end(), [](const NoteRow &a, const NoteRow &b) {
                return a.onsetCs != b.onsetCs ? a.onsetCs < b.onsetCs : a.pitch < b.pitch;
            });
            st = buildViewState(*snap, ahead, key, horizonCs, clock, true, true, true); // chord spelling, repeats merged, app chords
        } else {
            st = buildViewState(*snap, rows, key, clock, std::nullopt, true, true, true);
        }
    }
    // the readout: how far past the clock the generation is tracked, and how far the committed lead sheet reaches
    std::optional<std::pair<double, double>> readout;
    if (snap != nullptr && originCs.has_value()) {
        const double clock = static_cast<double>(now - *originCs);
        const double horizonCs = std::max(clock, snapHorizonS * 100.0);
        double lastBeat = -1e9;
        for (const auto &b: snap->beats)
            if (b.commit <= horizonCs)
                lastBeat = std::max(lastBeat, static_cast<double>(b.t));
        if (lastBeat > -1e8)
            readout = std::make_pair((horizonCs - clock) / 100.0, (lastBeat - clock) / 100.0);
    }
    view.setLookAhead(readout);
    auto engraved = st.has_value() ? engrave(*st) : Engraving{};
    view.setFrame(std::move(st), std::move(engraved));
}
