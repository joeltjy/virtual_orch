cmake_minimum_required(VERSION 3.22)
project(OplogReplay VERSION 0.0.1)

# oplog_replay: replay recorded session logs with the real models and write operation logs.
juce_add_console_app(OplogReplay PRODUCT_NAME "oplog_replay")
target_sources(OplogReplay PRIVATE oplog_replay/Main.cpp)
target_include_directories(OplogReplay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../app/include ${ONNXRUNTIME_INCLUDE})
target_link_directories(OplogReplay PRIVATE ${ONNXRUNTIME_LIB_DIR})
target_link_libraries(OplogReplay
    PRIVATE
        juce::juce_audio_utils
        juce::juce_osc
        onnxruntime
        VirtualOrchLibrary
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)
target_compile_definitions(OplogReplay PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)

# sample_render: play a piano MIDI file into the real pipeline (RT + OT) headless, in real time, and write the oplog
# (the sample viewer's backend: tools/sample_viewer).
juce_add_console_app(SampleRender PRODUCT_NAME "sample_render")
target_sources(SampleRender PRIVATE sample_render/Main.cpp)
target_include_directories(SampleRender PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../app/include ${ONNXRUNTIME_INCLUDE})
target_link_directories(SampleRender PRIVATE ${ONNXRUNTIME_LIB_DIR})
target_link_libraries(SampleRender
    PRIVATE
        juce::juce_audio_utils
        juce::juce_osc
        onnxruntime
        VirtualOrchLibrary
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)
target_compile_definitions(SampleRender PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)

# r66_probe: replay a session's piano through v1.6's model 2 and write every decision with its probabilities
# (tools/r66_probe/viewer.html reads it).
juce_add_console_app(R66Probe PRODUCT_NAME "r66_probe")
target_sources(R66Probe PRIVATE r66_probe/Main.cpp)
target_include_directories(R66Probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../app/include ${ONNXRUNTIME_INCLUDE})
target_link_directories(R66Probe PRIVATE ${ONNXRUNTIME_LIB_DIR})
target_link_libraries(R66Probe
    PRIVATE
        juce::juce_audio_utils
        onnxruntime
        VirtualOrchLibrary
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)
target_compile_definitions(R66Probe PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)

# cont_ref: an independent sampler for v1.6's model 1 (cont_r5), outside GroupTokenEngine (the ONNX call only).
juce_add_console_app(ContRef PRODUCT_NAME "cont_ref")
target_sources(ContRef PRIVATE cont_ref/Main.cpp)
target_include_directories(ContRef PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../app/include ${ONNXRUNTIME_INCLUDE})
target_link_directories(ContRef PRIVATE ${ONNXRUNTIME_LIB_DIR})
target_link_libraries(ContRef PRIVATE onnxruntime VirtualOrchLibrary juce::juce_audio_utils
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
target_compile_definitions(ContRef PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
