// OrchestraControls.cpp developed by Bob Tianqi Wei
#include "VirtualOrch/widgets/OrchestraControls.h"

#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/InstrumentUiColours.h"

#include <bit>
#include "VirtualOrch/OSCController.h"
#include "VirtualOrch/Sympathetic.h"
#include "VirtualOrch/ui/UiConstants.h"

namespace {

using juce::File;
using juce::String;

auto sourceDirectory() -> File {
    return File(VIRTUAL_ORCH_APP_DIR).getSiblingFile("sympathetic");
}

auto resourceDirectory() -> File {
    const auto binaryDirectory = File::getSpecialLocation(File::currentExecutableFile).getParentDirectory();
#if JUCE_MAC
    const auto bundled = binaryDirectory.getSiblingFile("Resources").getChildFile("sympathetic");
#else
    const auto bundled = binaryDirectory.getChildFile("sympathetic");
#endif
    return bundled.isDirectory() ? bundled : sourceDirectory();
}

auto findProgram(const String &name, const String &overrideName = {}) -> String {
    if (overrideName.isNotEmpty()) {
        const auto configured = juce::SystemStats::getEnvironmentVariable(overrideName, {});
        if (configured.isNotEmpty())
            return configured;
    }

    auto directories = juce::StringArray::fromTokens(
        juce::SystemStats::getEnvironmentVariable("PATH", ""), ":", {});
    directories.addArray({"/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/opt/anaconda3/bin"});
    for (const auto &directory: directories) {
        if (! File::isAbsolutePath(directory))
            continue;
        const auto candidate = File(directory).getChildFile(name);
        if (candidate.existsAsFile())
            return candidate.getFullPathName();
    }
    return {};
}

auto arucoPython() -> String {
    const auto configured = juce::SystemStats::getEnvironmentVariable("VIRTUAL_ORCH_ARUCO_PYTHON", {});
    if (configured.isNotEmpty())
        return configured;

    for (const auto &dir: {sourceDirectory(), resourceDirectory()}) {
        const auto virtualEnv = dir.getChildFile("aruco/.venv/bin/python");
        if (virtualEnv.existsAsFile())
            return virtualEnv.getFullPathName();
    }
    return findProgram("python3");
}

class SessionDirectory {
public:
    explicit SessionDirectory(const String &suffix)
        : directory(File::createTempFile(suffix)) {}

    ~SessionDirectory() { directory.deleteRecursively(); }

    const File directory;
};

void prepareStatus(juce::Label &label) {
    label.setMinimumHorizontalScale(1.0f);
    label.setJustificationType(juce::Justification::centredLeft);
}

} // namespace

class OrchestraControls::ConductingPage final : public juce::Component, private juce::Timer {
public:
    explicit ConductingPage(AppSession &sessionIn) : session(sessionIn) {
        prepareStatus(status);
        addAndMakeVisible(status);
        addChildComponent(openBrowser);
        openBrowser.onClick = [this] { openInBrowser(); };
    }

    ~ConductingPage() override { stop(); }

    void setSelected(bool selected) {
        const bool entered = selected && ! wasSelected;
        wasSelected = selected;
        if (entered && ! isTimerRunning())
            start();
    }

    void resized() override {
        auto area = getLocalBounds();
#if JUCE_WEB_BROWSER
        if (browser != nullptr) {
            browser->setBounds(area);
            return;
        }
#endif
        area = area.reduced(8);
        status.setBounds(area.removeFromTop(28));
        if (openBrowser.isVisible())
            openBrowser.setBounds(area.removeFromTop(26).removeFromLeft(126));
    }

private:
#if JUCE_WEB_BROWSER
    class Browser final : public juce::WebBrowserComponent {
    public:
        Browser(String allowed, String open, std::function<void()> onOpen)
            : juce::WebBrowserComponent(Options{}.withKeepPageLoadedWhenBrowserIsHidden()),
              allowedUrl(std::move(allowed)),
              openUrl(std::move(open)),
              openExternally(std::move(onOpen)) {}

        bool pageAboutToLoad(const String &url) override {
            if (url == openUrl) {
                juce::MessageManager::callAsync(openExternally);
                return false;
            }
            return url == allowedUrl || url == "about:blank";
        }

    private:
        const String allowedUrl, openUrl;
        const std::function<void()> openExternally;
    };
#endif

    void openInBrowser() {
        if (page.isEmpty())
            return;
#if JUCE_WEB_BROWSER
        browser.reset();
#endif
        status.setVisible(true);
        status.setText("Conducting is open in your browser.", juce::dontSendNotification);
        openBrowser.setVisible(true);
        resized();
        juce::URL(page).launchInDefaultBrowser();
    }

    void start() {
        status.setText("Starting Conducting…", juce::dontSendNotification);
        status.setVisible(true);
        openBrowser.setVisible(false);
        scratch.directory.createDirectory();
        ready.deleteFile();

        const auto node = findProgram("node", "VIRTUAL_ORCH_NODE");
        if (node.isEmpty()) {
            status.setText("Node.js is required for Conducting.", juce::dontSendNotification);
            return;
        }

        socket = std::make_unique<juce::DatagramSocket>();
        if (! socket->bindToPort(0, "127.0.0.1")) {
            status.setText("Could not open the local gesture receiver.", juce::dontSendNotification);
            return;
        }
        controller = std::make_unique<OSCController>(*socket);
        controller->onSympatheticGesture = [this] { receivedGesture = true; };

        auto settings = session.presetStore.settings.getOrCreateChildWithName("conducting", nullptr);
        const auto savedCamera = settings.getProperty("cameraName", "").toString();
        controller->onConductingCameraUsed = [this, settings](const String &name) mutable {
            if (name.isNotEmpty() && settings.getProperty("cameraName").toString() != name) {
                settings.setProperty("cameraName", name, nullptr);
                session.presetStore.saveSettings();
            }
        };
        token = juce::Uuid().toString();
        const auto script = resourceDirectory().getChildFile("sym_server.js");
        if (! script.existsAsFile()
            || ! relay.start({node, script.getFullPathName(), "--embedded", token,
                              String(socket->getBoundPort()), ready.getFullPathName(), savedCamera}, 0)) {
            stop();
            status.setText("Could not start the Conducting relay.", juce::dontSendNotification);
            return;
        }
        startTime = juce::Time::getMillisecondCounter();
        startTimer(33);
    }

    void stop() {
        stopTimer();
#if JUCE_WEB_BROWSER
        browser.reset();
#endif
        if (relay.isRunning()) {
            relay.kill();
            relay.waitForProcessToFinish(500);
        }
        controller.reset();
        socket.reset();
        ready.deleteFile();
        activityFile.deleteFile();
        lastActivity.clear();
        ready.withFileExtension(".port.tmp").deleteFile();
        page.clear();
        openBrowser.setVisible(false);
        status.setVisible(true);
        resized();
        if (receivedGesture) {
            auto &state = Sympathetic::state();
            state.outputMuted.store(false);
            state.enabled.store(false);
            state.reset();
        }
        receivedGesture = false;
    }

    void publishActivity() {
        const auto now = juce::Time::currentTimeMillis();
        const auto &gestures = Sympathetic::state();
        const auto tremolo = gestures.activeMarkerEffect(gestures.tremoloParts);
        const bool reduction = session.getPlaybackSource() == PlaybackSource::Reduction;
        const auto levels = session.activityLog.conductingLevels(now, [&](int instrument, int pitch) {
            if (reduction)
                return 127;
            const auto id = Sympathetic::soundingLocalId(instrument, pitch);
            const auto level = gestures.levelFor(id);
            return Sympathetic::inMask(tremolo, id) ? Sympathetic::State::tremoloLevel(level, now) : level;
        });
        constexpr std::array<const char *, PerformanceActivity::kSectorCount + 1> names{
            "French Horns", "Violin 1", "Flute", "Violin 2", "Oboe", "Viola", "Clarinet",
            "Cello", "Bassoon", "Bass", "Trumpets", "Trombones", "Tuba", "Piano", "Timpani"
        };
        juce::DynamicObject::Ptr parts = new juce::DynamicObject();
        for (size_t i = 0; i < levels.size(); ++i)
            if (levels[i] > 0)
                parts->setProperty(names[i], levels[i]);
        auto state = std::make_unique<juce::DynamicObject>();
        state->setProperty("activity", juce::var(parts.get()));
        state->setProperty("masterLevel", gestures.masterLevel.load());
        auto partLevels = std::make_unique<juce::DynamicObject>();
        String tangiblePart;
        const auto selection = gestures.tangibleSelection.load();
        for (const auto &part: Sympathetic::kParts) {
            const String name(part.name.data());
            partLevels->setProperty(name, gestures.partLevel(std::countr_zero(part.localIds)));
            if (tangiblePart.isEmpty() && (selection & part.localIds) != 0)
                tangiblePart = name;
        }
        state->setProperty("partLevels", juce::var(partLevels.release()));
        state->setProperty("tangiblePart", tangiblePart);
        const auto snapshot = juce::JSON::toString(juce::var(state.release()), true);
        if (snapshot != lastActivity && activityFile.replaceWithText(snapshot))
            lastActivity = snapshot;
    }

    void timerCallback() override {
        if (! relay.isRunning() || (page.isEmpty() && juce::Time::getMillisecondCounter() - startTime > 8000)) {
            stop();
            status.setText("Conducting relay could not start. Switch tabs to retry.",
                           juce::dontSendNotification);
            return;
        }
        publishActivity();
        if (page.isNotEmpty())
            return;

        const int port = ready.loadFileAsString().getIntValue();
        if (port <= 0)
            return;

        page = "http://127.0.0.1:" + String(port) + "/" + token + "/conduct.html";
#if JUCE_WEB_BROWSER
        const auto embeddedPage = page + "?embedded=1";
        const auto openUrl = page.upToLastOccurrenceOf("/", true, false) + "open-in-browser";
        const juce::Component::SafePointer<ConductingPage> safe(this);
        browser = std::make_unique<Browser>(embeddedPage, openUrl, [safe] {
            if (safe != nullptr)
                safe->openInBrowser();
        });
        status.setVisible(false);
        addAndMakeVisible(*browser);
        resized();
        browser->goToURL(embeddedPage);
#else
        status.setText("Use a browser for Conducting on this build.", juce::dontSendNotification);
        openBrowser.setVisible(true);
        resized();
#endif
    }

    AppSession &session;
    SessionDirectory scratch{".conducting"};
    const File ready = scratch.directory.getChildFile("ready.port");
    const File activityFile = scratch.directory.getChildFile("activity.json");
    String lastActivity;
    juce::ChildProcess relay;
    std::unique_ptr<juce::DatagramSocket> socket;
    std::unique_ptr<OSCController> controller;
#if JUCE_WEB_BROWSER
    std::unique_ptr<Browser> browser;
#endif
    juce::Label status;
    juce::TextButton openBrowser{"Open in Browser"};
    String token, page;
    uint32_t startTime = 0;
    bool wasSelected = false;
    bool receivedGesture = false;
};

class OrchestraControls::TangiblePage final : public juce::Component, private juce::Timer {
    enum VolumeMapping { slideVolume = 1, turnVolume, volumeOff };

public:
    explicit TangiblePage(AppSession &sessionIn) : session(sessionIn) {
        camera.setTextWhenNothingSelected("Camera");
        camera.setTitle("Camera");
        camera.addItem("Refresh Cameras", refreshCameraId);
        camera.onChange = [this] {
            const int id = camera.getSelectedId();
            if (id == refreshCameraId) {
                camera.setSelectedId(selectedCamera, juce::dontSendNotification);
                scanCameras();
            } else if (id > 0) {
                selectedCamera = id;
                camera.setTooltip(camera.getText());
            }
        };
        cameraButton.setTitle("Start camera");
        cameraButton.setEnabled(false);
        volumeMode.addItem("Off", volumeOff);
        volumeMode.addItem("Slide", slideVolume);
        volumeMode.addItem("Turn", turnVolume);
        volumeMode.setSelectedId(volumeOff, juce::dontSendNotification);
        volumeMode.onChange = [this] {
            if (volumeMode.getSelectedId() == volumeOff)
                Sympathetic::state().setPartLevel(~uint32_t{0}, 127);
        };
        volumeMode.setTitle("Mapping Mode");
        volumeMode.setTooltip("Mapping Mode: Off resets part volumes to 100%. Slide up or turn clockwise for louder. Shake once for short notes, repeatedly for tremolo, or move closer to accent new notes.");
        prepareStatus(status);
        status.setMinimumHorizontalScale(0.75f);
        status.setFont(juce::Font(12.0f));
        prepareStatus(listHeading);
        listHeading.setMinimumHorizontalScale(0.75f);
        listHeading.setFont(juce::Font(12.0f, juce::Font::bold));
        for (size_t i = 0; i < markerRows.size(); ++i) {
            auto &row = markerRows[i];
            row.id = static_cast<int>(i) + 1;
            row.name = String(Sympathetic::kMarkerParts[i].name.data());
            row.colour = InstrumentUiColours::forActiveInstrument(std::countr_zero(Sympathetic::kMarkerParts[i].localIds));
            markerList.addAndMakeVisible(row);
        }
        for (size_t i = 0; i < groupHeadings.size(); ++i) {
            auto &heading = groupHeadings[i];
            prepareStatus(heading);
            heading.setFont(juce::Font(11.0f, juce::Font::bold));
            heading.setText(groupNames[i], juce::dontSendNotification);
            heading.setColour(juce::Label::textColourId, UiConstants::workspaceWidgetTitleTextColour.withAlpha(0.64f));
            markerList.addAndMakeVisible(heading);
        }
        markerViewport.setViewedComponent(&markerList, false);
        markerViewport.setScrollBarsShown(true, false);
        showMarkers({});

        for (auto *component: std::initializer_list<juce::Component *>{
                 &preview, &camera, &cameraButton, &printButton, &volumeMode, &status, &listHeading, &markerViewport})
            addAndMakeVisible(component);
        cameraButton.onClick = [this] {
            if (tracking != nullptr)
                stopTracking();
            else
                startTracking();
        };
        printButton.onClick = [this] { showPrintOptions(); };
    }

    ~TangiblePage() override {
        stopTracking();
        finish(printing);
        finish(scanning);
        stopTimer();
    }

    void setSelected(bool selected) {
        if (selected && ! wasSelected && tracking == nullptr)
            scanCameras();
        wasSelected = selected;
    }

    void stopTracking() {
        if (tracking == nullptr)
            return;

        auto &gestures = Sympathetic::state();
        gestures.tangibleMask.store(Sympathetic::kTangibleInactive);
        gestures.tremoloParts.store(0);
        gestures.staccatoParts.store(0);
        gestures.accentParts.store(0);
        gestures.tangibleSelection.store(0);
        visiblePresets = 0;
        updateGenerationMarker(false);
        motion.fill({});
        finish(tracking);
        frameFile.deleteFile();
        frameFile.withFileExtension(".tmp").deleteFile();
        preview.setImage({});
        cameraButton.setButtonText("Start Camera");
        cameraButton.setTitle("Start camera");
        camera.setEnabled(true);
        showMarkers({});
        setStatus({});
    }

    void paint(juce::Graphics &g) override {
        g.setColour(UiConstants::workspacePageBackground);
        g.fillRoundedRectangle(preview.getBounds().toFloat(), 6.0f);
    }

    void resized() override {
        auto area = getLocalBounds().reduced(7);
        constexpr int gap = 5;
        const int bodyWidth = juce::jmax(0, area.getWidth() - gap);
        const int preferredWidth = markerListWidth(area.getHeight() - trackingHeadingHeight);
        const int statusWidth = juce::jmin(preferredWidth, bodyWidth * 9 / 20);
        auto details = area.removeFromRight(statusWidth);
        area.removeFromRight(gap);
        listHeading.setBounds(details.removeFromTop(trackingHeadingHeight));
        markerViewport.setBounds(details);
        resizeMarkerList();

        auto toolbar = area.removeFromTop(25);
        const int usable = juce::jmax(0, toolbar.getWidth() - 3 * gap);
        const int startWidth = juce::jmin(100, usable * 2 / 5);
        const int printWidth = juce::jmin(112, usable / 5);
        const int mappingWidth = juce::jmin(118, usable / 5);
        const auto take = [&](int width) {
            auto bounds = toolbar.removeFromLeft(width);
            toolbar.removeFromLeft(gap);
            return bounds;
        };
        camera.setBounds(take(usable - startWidth - printWidth - mappingWidth));
        cameraButton.setBounds(take(startWidth));
        volumeMode.setBounds(take(mappingWidth));
        volumeMode.changeItemText(volumeOff, mappingWidth >= 112 ? "Mapping: Off" : "Off");
        volumeMode.changeItemText(slideVolume, mappingWidth >= 112 ? "Mapping: Slide" : "Slide");
        volumeMode.changeItemText(turnVolume, mappingWidth >= 112 ? "Mapping: Turn" : "Turn");
        printButton.setBounds(toolbar);
        printButton.setButtonText(printWidth >= 91 ? "Print Markers" : "Print");

        area.removeFromTop(gap);
        status.setBounds(area.removeFromTop(status.getText().isEmpty() ? 0 : trackingHeadingHeight));
        preview.setBounds(area);
    }

private:
    static constexpr int generationMarkerId = static_cast<int>(Sympathetic::kMarkerParts.size()) + MoodPresets::kCount + 2;
    static constexpr int refreshCameraId = 10000;
    static constexpr int trackingHeadingHeight = 20;
    static constexpr int groupHeadingHeight = 14;
    static constexpr int minMarkerRowHeight = 13;
    static constexpr std::array<int, 5> groupStarts{0, 4, 8, 12, static_cast<int>(Sympathetic::kMarkerParts.size())};
    static constexpr std::array<const char *, 4> groupNames{"Strings", "Woodwinds", "Brass", "Other"};

    struct MarkerDetails {
        bool active = false;
        int angle = 0;
        float level = 0.0f;
        String actions;
    };

    struct MarkerRow : juce::Component, juce::SettableTooltipClient {
        int id = 0;
        String name;
        juce::Colour colour;
        MarkerDetails details;
        static constexpr int padding = 4;
        static constexpr float maxFontHeight = 12.0f;

        static int idWidth(const juce::Font &font) {
            return font.getStringWidth(String(Sympathetic::kMarkerParts.size())) + 5;
        }

        static int angleWidth(const juce::Font &font) {
            return font.getStringWidth(String("359") + String::charToString(0x00b0)) + 6;
        }

        static int volumeWidth(const juce::Font &font) {
            return font.getStringWidth("100%") + 8;
        }

        void paint(juce::Graphics &g) override {
            auto bounds = getLocalBounds();
            const auto text = UiConstants::workspaceWidgetTitleTextColour;
            const auto tint = colour.withMultipliedSaturation(0.55f);
            if (details.active) {
                g.setColour(tint.withAlpha(0.15f));
                g.fillRoundedRectangle(bounds.reduced(1, 1).toFloat(), 4.0f);
            }
            bounds.reduce(padding, 0);
            const float fontHeight = juce::jlimit(9.0f, maxFontHeight, static_cast<float>(bounds.getHeight() - 3));
            const juce::Font font(fontHeight);
            g.setFont(font);
            g.setColour(text.withAlpha(details.active ? 0.72f : 0.45f));
            g.drawText(String(id), bounds.removeFromLeft(idWidth(font)), juce::Justification::centredLeft);
            if (details.active) {
                auto volume = bounds.removeFromRight(juce::jmin(volumeWidth(font), bounds.getWidth() / 3)).reduced(2, 0);
                auto angle = bounds.removeFromRight(juce::jmin(angleWidth(font), bounds.getWidth() / 3));
                g.setColour(text);
                g.drawFittedText(String(details.angle) + String::charToString(0x00b0), angle,
                                 juce::Justification::centredRight, 1, 0.75f);
                auto track = volume.removeFromBottom(3).withTrimmedBottom(1);
                g.drawFittedText(String(juce::roundToInt(details.level * 100.0f)) + "%", volume,
                                 juce::Justification::centredRight, 1, 0.75f);
                g.setColour(tint.withAlpha(0.22f));
                g.fillRoundedRectangle(track.toFloat(), 1.0f);
                g.setColour(tint);
                g.fillRoundedRectangle(track.toFloat().withWidth(static_cast<float>(track.getWidth()) * details.level), 1.0f);
            }
            g.setColour(details.active ? tint.interpolatedWith(text, 0.38f) : text.withAlpha(0.57f));
            if (details.actions.isNotEmpty()
                && font.getStringWidth(name + "   " + details.actions) < bounds.getWidth()) {
                g.drawText(name, bounds.removeFromLeft(font.getStringWidth(name + "   ")),
                           juce::Justification::centredLeft);
                g.setColour(text.withAlpha(0.65f));
                g.drawText(details.actions, bounds, juce::Justification::centredLeft);
            } else {
                g.drawFittedText(name, bounds, juce::Justification::centredLeft, 1, 0.6f);
            }
        }
    };

    void setStatus(const String &message) {
        const bool visibilityChanged = status.getText().isEmpty() != message.isEmpty();
        status.setText(message, juce::dontSendNotification);
        status.setTooltip(message);
        if (visibilityChanged) {
            resized();
            repaint();
        }
    }

    static void finish(std::unique_ptr<juce::ChildProcess> &process) {
        if (process != nullptr && process->isRunning()) {
            process->kill();
            process->waitForProcessToFinish(500);
        }
        process.reset();
    }

    bool prepareWorker() {
        const auto directoryResult = scratch.directory.createDirectory();
        if (directoryResult.failed()) {
            setStatus(directoryResult.getErrorMessage());
            return false;
        }

        juce::Array<juce::var> entries;
        int id = 1;
        const auto addMarker = [&](const String &name, juce::Colour colour) {
            auto entry = std::make_unique<juce::DynamicObject>();
            entry->setProperty("id", id++);
            entry->setProperty("name", name);
            entry->setProperty("colour", colour.toDisplayString(false));
            entries.add(juce::var(entry.release()));
        };
        for (const auto &part: Sympathetic::kMarkerParts)
            addMarker(String(part.name.data()), InstrumentUiColours::forActiveInstrument(std::countr_zero(part.localIds)));
        for (const auto &preset: MoodPresets::all())
            addMarker(preset.name, InstrumentUiColours::fromPalette(preset.colour));
        addMarker("No preset", InstrumentUiColours::fromPalette(LaunchpadLighting::kWhite));
        addMarker("Generation", UiConstants::controlAccent);
        if (! manifest.replaceWithText(juce::JSON::toString(juce::var(entries)))) {
            setStatus("Could not write the marker assignments.");
            return false;
        }
        return true;
    }

    auto runWorker(const String &mode, const File &result, const juce::StringArray &options)
        -> std::unique_ptr<juce::ChildProcess> {
        const auto python = arucoPython();
        if (python.isEmpty() || ! prepareWorker()) {
            if (python.isEmpty())
                setStatus("Python 3 with OpenCV and ReportLab is required.");
            return nullptr;
        }

        result.deleteFile();
        const auto script = resourceDirectory().getChildFile("aruco/worker.py");
        juce::StringArray args{python, "-B", script.getFullPathName(), mode,
                               manifest.getFullPathName(), result.getFullPathName()};
        args.addArray(options);
        auto worker = std::make_unique<juce::ChildProcess>();
        if (! script.existsAsFile() || ! worker->start(args, 0)) {
            setStatus("Could not start the ArUco worker.");
            return nullptr;
        }
        startTimer(70);
        return worker;
    }

    void scanCameras() {
        if (tracking != nullptr || scanning != nullptr)
            return;

        scanning = runWorker("devices", deviceResult, {});
        if (scanning != nullptr) {
            camera.setEnabled(false);
            cameraButton.setEnabled(false);
            setStatus("Looking for cameras…");
        }
    }

    void updateCameras() {
        const auto result = juce::JSON::parse(deviceResult);
        auto previous = cameraIds[selectedCamera - 1];
        if (previous.isEmpty())
            previous = session.presetStore.settings.getChildWithName("tangible").getProperty("cameraId", "").toString();
        camera.clear(juce::dontSendNotification);
        cameraIds.clear();
        const auto devices = result.getProperty("devices", {});
        if (const auto *list = devices.getArray()) {
            for (const auto &device: *list) {
                cameraIds.add(device.getProperty("id", {}).toString());
                camera.addItem(device.getProperty("name", {}).toString(), cameraIds.size());
            }
        }

        if (! cameraIds.isEmpty())
            camera.addSeparator();
        camera.addItem("Refresh Cameras", refreshCameraId);
        selectedCamera = cameraIds.isEmpty() ? 0 : juce::jmax(0, cameraIds.indexOf(previous)) + 1;
        camera.setSelectedId(selectedCamera, juce::dontSendNotification);
        camera.setTooltip(camera.getText());
        setStatus(cameraIds.isEmpty() ? result.getProperty("error", "No cameras found.").toString() : String());
        scanning.reset();
        camera.setEnabled(true);
        cameraButton.setEnabled(selectedCamera > 0);
    }

    void startTracking() {
        const auto selected = selectedCamera - 1;
        if (! juce::isPositiveAndBelow(selected, cameraIds.size()))
            return;

        tracking = runWorker("track", frameFile, {"--camera", cameraIds[selected]});
        if (tracking == nullptr)
            return;

        lastFrame = lastPreviewFrame = 0;
        cameraWaiting = true;
        lastFrameTime = juce::Time::getMillisecondCounter();
        cameraButton.setButtonText("Stop Camera");
        cameraButton.setTitle("Stop camera");
        camera.setEnabled(false);
        setStatus({});
        showMarkers({});
    }

    void showPrintOptions() {
        auto *dialog = new juce::AlertWindow("Print Markers", {}, juce::AlertWindow::NoIcon);
        dialog->addComboBox("paper", {"US Letter", "A4"}, "Paper");
        dialog->getComboBoxComponent("paper")->setSelectedId(printPaper, juce::dontSendNotification);
        dialog->addTextEditor("size", printSize, "Marker Size (mm)");
        dialog->getTextEditor("size")->setInputRestrictions(5, "0123456789.");
        dialog->getTextEditor("size")->setTooltip("Width of the black square.");
        dialog->addButton("Export PDF", 1, juce::KeyPress(juce::KeyPress::returnKey));
        dialog->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
        dialog->enterModalState(true, juce::ModalCallbackFunction::create(
            [safe = juce::Component::SafePointer<TangiblePage>(this), dialog](int result) {
                if (safe == nullptr || result != 1)
                    return;
                const auto size = dialog->getTextEditorContents("size");
                if (size.getDoubleValue() <= 0.0) {
                    juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Print Markers",
                                                           "Enter a marker size greater than zero.");
                    return;
                }
                const auto *paper = dialog->getComboBoxComponent("paper");
                safe->printPaper = paper->getSelectedId();
                safe->printSize = size;
                safe->choosePdf(paper->getText(), size);
            }), true);
    }

    void choosePdf(const String &paper, const String &size) {
        chooser = std::make_unique<juce::FileChooser>(
            "Save Printable Markers",
            File::getSpecialLocation(File::userDocumentsDirectory).getChildFile("Orchestra Markers.pdf"),
            "*.pdf");
        chooser->launchAsync(juce::FileBrowserComponent::saveMode
                                 | juce::FileBrowserComponent::canSelectFiles
                                 | juce::FileBrowserComponent::warnAboutOverwriting,
            [safe = juce::Component::SafePointer<TangiblePage>(this), paper, size](const juce::FileChooser &dialog) {
                if (safe == nullptr || dialog.getResult() == File())
                    return;
                safe->pdfFile = dialog.getResult().withFileExtension(".pdf");
                safe->printing = safe->runWorker("pdf", safe->printResult,
                    {"--pdf", safe->pdfFile.getFullPathName(), "--paper", paper, "--size", size});
                if (safe->printing != nullptr) {
                    safe->printButton.setEnabled(false);
                    safe->setStatus("Creating printable markers…");
                }
            });
    }

    using MarkerSnapshot = std::array<MarkerDetails, Sympathetic::kMarkerParts.size()>;

    int markerListWidth(int availableHeight) const {
        const juce::Font font(MarkerRow::maxFontHeight);
        int nameWidth = 0;
        for (const auto &row : markerRows)
            nameWidth = juce::jmax(nameWidth, font.getStringWidth(row.name));

        const int rowWidth = 2 * MarkerRow::padding + MarkerRow::idWidth(font)
                           + nameWidth + MarkerRow::angleWidth(font) + MarkerRow::volumeWidth(font);
        const auto headingFont = listHeading.getFont();
        const int maxMarkers = generationMarkerId;
        const int headingWidth = juce::jmax(headingFont.getStringWidth("Tracking  ·  " + String(maxMarkers) + " markers"),
                                           headingFont.getStringWidth("Camera off  ·  0 markers")) + 10;
        const int minHeight = static_cast<int>(groupHeadings.size()) * groupHeadingHeight
                            + static_cast<int>(markerRows.size()) * minMarkerRowHeight;
        const int scrollbar = availableHeight < minHeight ? markerViewport.getScrollBarThickness() : 0;
        return juce::jmax(rowWidth + scrollbar, headingWidth);
    }

    void resizeMarkerList() {
        const int headingsHeight = groupHeadingHeight * static_cast<int>(groupHeadings.size());
        const int rowCount = static_cast<int>(markerRows.size());
        const int rowHeight = juce::jlimit(minMarkerRowHeight, 19, (markerViewport.getHeight() - headingsHeight) / rowCount);
        const int height = headingsHeight + rowHeight * rowCount;
        const int scrollbar = height > markerViewport.getHeight() ? markerViewport.getScrollBarThickness() : 0;
        markerList.setSize(juce::jmax(0, markerViewport.getWidth() - scrollbar), height);

        auto bounds = markerList.getLocalBounds();
        for (size_t group = 0; group < groupHeadings.size(); ++group) {
            groupHeadings[group].setBounds(bounds.removeFromTop(groupHeadingHeight));
            for (int i = groupStarts[group]; i < groupStarts[group + 1]; ++i)
                markerRows[static_cast<size_t>(i)].setBounds(bounds.removeFromTop(rowHeight));
        }
    }

    void showMarkers(const MarkerSnapshot &snapshot, const String &handStatus = {}, int count = 0) {
        const String state = tracking == nullptr ? "Camera off" : cameraWaiting ? "Waiting" : "Tracking";
        listHeading.setText(state + "  ·  " + String(count) + (count == 1 ? " marker" : " markers"),
                            juce::dontSendNotification);
        listHeading.setTooltip(handStatus);
        for (size_t i = 0; i < markerRows.size(); ++i) {
            auto &row = markerRows[i];
            row.details = snapshot[i];
            auto tooltip = String(row.id) + "  " + row.name;
            if (row.details.active) {
                tooltip += "  ·  " + String(row.details.angle) + String::charToString(0x00b0)
                           + "  ·  " + String(juce::roundToInt(row.details.level * 100.0f)) + "%";
                if (row.details.actions.isNotEmpty())
                    tooltip += "\n" + row.details.actions;
            }
            row.setTooltip(tooltip);
            row.repaint();
        }
    }

    void updateGenerationMarker(bool visible) {
        if (visible != generationMarkerVisible) {
            generationMarkerVisible = visible;
            generationStartPending = visible;
            if (! visible && session.outputPlayback.isThreadRunning() && ! session.isGenerationStopping())
                session.stopGeneration();
        }
        if (generationStartPending && ! session.isGenerationStopping()) {
            generationStartPending = false;
            if (! session.outputPlayback.isThreadRunning())
                session.startGeneration();
        }
    }

    void readTracking() {
        const auto frame = juce::JSON::parse(frameFile);
        const auto now = juce::Time::getMillisecondCounter();
        const auto error = frame.getProperty("error", {}).toString();
        if (error.isNotEmpty() || ! tracking->isRunning()) {
            stopTracking();
            setStatus(error.isNotEmpty() ? error : "ArUco tracking ended.");
            return;
        }

        const int frameNumber = frame.getProperty("frame", 0);
        if (frameNumber == lastFrame) {
            if (lastFrame != 0 && now - lastFrameTime > 750 && ! cameraWaiting) {
                cameraWaiting = true;
                Sympathetic::state().tangibleMask.store(0);
                Sympathetic::state().tangibleSelection.store(0);
                visiblePresets = 0;
                updateGenerationMarker(false);
                motion.fill({});
                showMarkers({});
                setStatus({});
            } else if (lastFrame == 0 && now - lastFrameTime > 45000) {
                stopTracking();
                setStatus("The camera did not send a frame. Check access or choose another device.");
            }
            return;
        }

        if (lastFrame == 0) {
            auto settings = session.presetStore.settings.getOrCreateChildWithName("tangible", nullptr);
            const auto cameraId = cameraIds[selectedCamera - 1];
            if (cameraId.isNotEmpty() && settings.getProperty("cameraId").toString() != cameraId) {
                settings.setProperty("cameraId", cameraId, nullptr);
                session.presetStore.saveSettings();
            }
        }
        if (cameraWaiting) {
            cameraWaiting = false;
            setStatus({});
        }
        lastFrame = frameNumber;
        lastFrameTime = now;
        uint32_t mask = 0, presets = 0;
        bool generationVisible = false;
        const auto ids = frame.getProperty("ids", {});
        if (const auto *array = ids.getArray()) {
            for (const auto &value: *array) {
                const auto id = static_cast<int>(value);
                generationVisible |= id == generationMarkerId;
                mask |= Sympathetic::markerMask(id);
                const auto preset = id - static_cast<int>(Sympathetic::kMarkerParts.size()) - 1;
                if (preset >= 0 && preset <= MoodPresets::kCount)
                    presets |= uint32_t{1} << preset;
            }
        }
        if (const auto entered = presets & ~visiblePresets) {
            const auto preset = std::countr_zero(entered);
            auto &grid = session.midiInputProcess.getLaunchpadGrid();
            const auto column = preset == MoodPresets::kCount ? LaunchpadGrid::kSideCol : preset;
            grid.handleInput(LaunchpadGrid::kPresetRow, column, true);
        }
        visiblePresets = presets;
        if (mask == 0 && (presets != 0 || generationVisible))
            mask = Sympathetic::kTangibleInactive;

        auto &gestures = Sympathetic::state();
        uint32_t tremolo = 0, staccato = 0, accent = 0;
        uint32_t selection = 0;
        int selectionPriority = 0;
        const auto previousSelection = gestures.tangibleSelection.load();
        MarkerSnapshot markerDetails;
        const auto handStatus = frame.getProperty("hand_status", {}).toString();
        const auto mapping = volumeMode.getSelectedId();

        const auto markers = frame.getProperty("markers", {});
        if (const auto *array = markers.getArray()) {
            for (const auto &marker: *array) {
                const int id = marker.getProperty("id", 0);
                if (Sympathetic::markerMask(id) == 0)
                    continue;
                const auto &part = Sympathetic::kMarkerParts[static_cast<size_t>(id - 1)];
                const int angle = marker.getProperty("angle", 0);
                const auto hand = marker.getProperty("hand", {}).toString();
                const int priority = hand.contains("Holding") ? 2 : hand.contains("Pointing") ? 1 : 0;
                if (priority > 0 && (priority > selectionPriority
                    || (priority == selectionPriority && previousSelection == part.localIds))) {
                    selection = part.localIds;
                    selectionPriority = priority;
                }
                const int localId = std::countr_zero(part.localIds);
                auto &previous = motion[static_cast<size_t>(id - 1)];
                const int sample = marker.getProperty("sample", 0);
                if (sample > previous.sample) {
                    const bool turn = mapping == turnVolume;
                    const auto size = static_cast<float>(marker.getProperty("size", 0.0));
                    const auto aspect = static_cast<float>(marker.getProperty("aspect", 1.0));
                    const bool frontFacing = aspect >= 0.85f;
                    const bool continuous = previous.sample != 0 && now - previous.time < 280;
                    const auto y = static_cast<float>(marker.getProperty("y", 0.0));
                    if (continuous && turn && frontFacing && previous.wasTurning) {
                        const int change = (angle - previous.angle + 540) % 360 - 180;
                        if (std::abs(change) >= 3) {
                            const auto level = gestures.partLevel(localId) + juce::roundToInt(change * 127.0f / 270.0f);
                            gestures.setPartLevel(part.localIds, level);
                            previous.angle = angle;
                        }
                    } else {
                        previous.angle = angle;
                    }
                    if (! continuous || mapping != slideVolume || previous.wasTurning) {
                        previous.volumeY = y;
                    } else if (std::abs(y - previous.volumeY) >= 0.015f) {
                        const float target = juce::jlimit(0.0f, 1.0f, (0.94f - y) / 0.88f);
                        gestures.setPartLevel(part.localIds, juce::roundToInt(target * 127.0f));
                        previous.volumeY = y;
                    }
                    if (previous.sample == 0 || now - previous.time >= 350) {
                        previous.referenceSize = 0.0f;
                        previous.close = false;
                    }
                    if (frontFacing && previous.referenceSize <= 0.0f)
                        previous.referenceSize = size;
                    previous.close = frontFacing && previous.referenceSize > 0.0f
                                     && size > previous.referenceSize * (previous.close ? 1.16f : 1.25f);
                    previous.sample = sample;
                    previous.time = now;
                    previous.wasTurning = turn && frontFacing;
                }
                const auto reversals = marker.getProperty("reversals", {});
                if (const auto *events = reversals.getArray()) {
                    for (const auto &event: *events) {
                        const int eventFrame = event.getProperty("frame", 0);
                        if (eventFrame <= previous.lastReversalFrame)
                            continue;
                        const int age = event.getProperty("age_ms", 0);
                        previous.shake.reversal(now - static_cast<uint32_t>(juce::jlimit(0, 750, age)));
                        previous.lastReversalFrame = eventFrame;
                    }
                }
                previous.shake.update(now);
                const bool shaking = previous.shake.tremolo(now);
                const bool shortNotes = previous.shake.shortNotes(now);
                if (shaking)
                    tremolo |= part.localIds;
                if (shortNotes)
                    staccato |= part.localIds;
                if (previous.close)
                    accent |= part.localIds;
                juce::StringArray effects;
                if (shaking) effects.add("Tremolo");
                if (shortNotes) effects.add("Short");
                if (previous.close) effects.add("Accent");
                if (hand.isNotEmpty()) effects.add(hand);
                markerDetails[static_cast<size_t>(id - 1)] =
                    {true, angle, gestures.levelFor(localId) / 127.0f, effects.joinIntoString("  ·  ")};
            }
        }
        for (size_t i = 0; i < motion.size(); ++i)
            if ((mask & Sympathetic::kMarkerParts[i].localIds) == 0)
                motion[i] = {};

        gestures.tremoloParts.store(tremolo);
        gestures.staccatoParts.store(staccato);
        gestures.accentParts.store(accent);
        gestures.tangibleMask.store(mask);
        gestures.tangibleSelection.store(selection);
        updateGenerationMarker(generationVisible);
        showMarkers(markerDetails, handStatus, ids.isArray() ? ids.size() : 0);

        const int previewFrame = frame.getProperty("preview_frame", 0);
        if (previewFrame == lastPreviewFrame)
            return;
        lastPreviewFrame = previewFrame;
        juce::MemoryOutputStream decoded;
        if (juce::Base64::convertFromBase64(decoded, frame.getProperty("preview", {}).toString()))
            preview.setImage(juce::ImageFileFormat::loadFrom(decoded.getData(), decoded.getDataSize()),
                             juce::RectanglePlacement::centred);
    }

    void timerCallback() override {
        if (tracking != nullptr)
            readTracking();
        if (printing != nullptr && ! printing->isRunning()) {
            const auto result = juce::JSON::parse(printResult);
            printing.reset();
            printButton.setEnabled(true);
            if (static_cast<bool>(result.getProperty("ok", false))) {
                setStatus("Printable markers saved.");
                pdfFile.startAsProcess();
            } else {
                setStatus(result.getProperty("error", "Could not create the marker PDF.").toString());
            }
        }
        if (scanning != nullptr && ! scanning->isRunning())
            updateCameras();
        if (tracking == nullptr && printing == nullptr && scanning == nullptr)
            stopTimer();
    }

    SessionDirectory scratch{".tangible"};
    const File manifest = scratch.directory.getChildFile("markers.json");
    const File frameFile = scratch.directory.getChildFile("frame.json");
    const File printResult = scratch.directory.getChildFile("print.json");
    const File deviceResult = scratch.directory.getChildFile("devices.json");
    File pdfFile;
    std::unique_ptr<juce::ChildProcess> tracking, printing, scanning;
    std::unique_ptr<juce::FileChooser> chooser;
    AppSession &session;
    uint32_t visiblePresets = 0;
    juce::ImageComponent preview;
    juce::Label status, listHeading;
    std::array<MarkerRow, Sympathetic::kMarkerParts.size()> markerRows;
    std::array<juce::Label, groupNames.size()> groupHeadings;
    juce::Component markerList;
    juce::Viewport markerViewport;
    juce::TooltipWindow tooltips{this, 450};
    struct MarkerMotion {
        Sympathetic::MarkerShake shake;
        uint32_t time = 0;
        int angle = 0, sample = 0, lastReversalFrame = 0;
        float volumeY = 0.0f, referenceSize = 0.0f;
        bool wasTurning = false, close = false;
    };
    std::array<MarkerMotion, Sympathetic::kMarkerParts.size()> motion{};
    juce::ComboBox camera, volumeMode;
    juce::TextButton cameraButton{"Start Camera"}, printButton{"Print Markers"};
    String printSize{"25"};
    int printPaper = 1, selectedCamera = 0;
    juce::StringArray cameraIds;
    bool wasSelected = false;
    bool cameraWaiting = false;
    bool generationMarkerVisible = false;
    bool generationStartPending = false;
    int lastFrame = 0, lastPreviewFrame = 0;
    uint32_t lastFrameTime = 0;
};

OrchestraControls::OrchestraControls(AppSession &session, juce::Component &seatingPlan)
    : juce::TabbedComponent(juce::TabbedButtonBar::TabsAtTop),
      conducting(std::make_unique<ConductingPage>(session)),
      tangible(std::make_unique<TangiblePage>(session)) {
    setOutline(0);
    setIndent(0);
    setTabBarDepth(26);
    const auto colour = UiConstants::workspaceWidgetTitleBarBackground;
    addTab("Orchestra", colour, &seatingPlan, false);
    addTab("Conducting", colour, conducting.get(), false);
    addTab("Tangible", colour, tangible.get(), false);
}

OrchestraControls::~OrchestraControls() {
    clearTabs();
}

void OrchestraControls::currentTabChanged(int, const String &) {
    updateVisibility();
}

void OrchestraControls::updateVisibility() {
    const bool shown = isShowing();
    conducting->setSelected(shown && getCurrentTabIndex() == 1);
    tangible->setSelected(shown && getCurrentTabIndex() == 2);
}
