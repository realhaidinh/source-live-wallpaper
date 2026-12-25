#include <doctest/doctest.h>

#include "slw/ipc/protocol.hpp"
#ifdef _WIN32
#include "slw/ipc/pipe_win32.hpp"
#endif

#include <chrono>
#include <thread>
#include <vector>

TEST_CASE("IPC frame encoding, decoding, and 1 MiB cap enforcement (M8)") {
    const auto payload = slw::ipc::SerializeLoadMap(slw::ipc::LoadMapPayload{ "background03", true });
    auto encoded = slw::ipc::EncodeFrame(slw::ipc::MsgType::LoadMap, payload, slw::ipc::kFlagNone);
    REQUIRE(encoded.has_value());
    CHECK(encoded->size() == slw::ipc::kFrameHeaderBytes + payload.size());

    auto decoded = slw::ipc::DecodeFrame(*encoded);
    REQUIRE(decoded.has_value());
    CHECK(decoded->msgType == slw::ipc::MsgType::LoadMap);
    CHECK(decoded->flags == slw::ipc::kFlagNone);

    auto lm = slw::ipc::DeserializeLoadMap(decoded->payload);
    REQUIRE(lm.has_value());
    CHECK(lm->mapName == "background03");
    CHECK(lm->persist == true);

    // Reject oversized payload > 1 MiB
    std::vector<std::byte> tooBig(slw::ipc::kMaxPayloadBytes + 1u);
    CHECK(!slw::ipc::EncodeFrame(slw::ipc::MsgType::Ack, tooBig).has_value());

    // Reject truncated header
    std::vector<std::byte> tiny(4);
    CHECK(!slw::ipc::DecodeFrameHeader(tiny).has_value());
}

TEST_CASE("IPC payload serialization round-trip (M8)") {
    // Telemetry
    slw::ipc::TelemetryPayload tel{};
    tel.fps = 59.8;
    tel.fpsCap = 60;
    tel.avgRecCpuMs = 0.25;
    tel.avgWallMs = 0.80;
    tel.ramMb = 285.5;
    tel.drawCalls = 612;
    tel.totalFrames = 12345;
    tel.recoveries = 1;
    tel.paused = false;
    tel.pauseReasons = "None";
    tel.currentMap = "background02";
    tel.activeMonitor = "\\\\.\\DISPLAY1";
    tel.desktopMode = "ClassicWorkerW";
    tel.lastLoadMs = 84.2f;
    tel.lastLoadCacheHit = true;

    auto telOut = slw::ipc::DeserializeTelemetry(slw::ipc::SerializeTelemetry(tel));
    REQUIRE(telOut.has_value());
    CHECK(telOut->fps == doctest::Approx(59.8));
    CHECK(telOut->fpsCap == 60u);
    CHECK(telOut->drawCalls == 612u);
    CHECK(telOut->totalFrames == 12345u);
    CHECK(telOut->currentMap == "background02");
    CHECK(telOut->lastLoadCacheHit == true);

    // ConfigData
    slw::Config cfg{};
    cfg.gameDir = "E:/hl2";
    cfg.map = "background05";
    cfg.fpsCap = 30;
    cfg.exposure = 1.25f;
    cfg.pauseOnBattery = true;
    cfg.monitor = "span";
    cfg.enableDiskCache = true;
    cfg.cameraOverride = slw::CameraOverride{ glm::vec3(1, 2, 3), glm::vec3(4, 5, 6), 85.0f };

    auto cfgOut = slw::ipc::DeserializeConfigData(slw::ipc::SerializeConfigData(cfg));
    REQUIRE(cfgOut.has_value());
    CHECK(cfgOut->map == "background05");
    CHECK(cfgOut->monitor == "span");
    REQUIRE(cfgOut->cameraOverride.has_value());
    CHECK(cfgOut->cameraOverride->fov == doctest::Approx(85.0f));

    // MapList & MonitorList
    std::vector<std::string> maps = { "background01", "background02", "d1_trainstation_01" };
    auto mapsOut = slw::ipc::DeserializeMapList(slw::ipc::SerializeMapList(maps));
    REQUIRE(mapsOut.has_value());
    CHECK(*mapsOut == maps);

    std::vector<slw::ipc::MonitorEntry> mons = {
        { 0, "\\\\.\\DISPLAY1", "DISPLAY1 (1920x1080) [Primary]", 0, 0, 1920, 1080, true }
    };
    auto monsOut = slw::ipc::DeserializeMonitorList(slw::ipc::SerializeMonitorList(mons));
    REQUIRE(monsOut.has_value());
    REQUIRE(monsOut->size() == 1);
    CHECK((*monsOut)[0].deviceName == "\\\\.\\DISPLAY1");
    CHECK((*monsOut)[0].isPrimary == true);
}

#ifdef _WIN32
TEST_CASE("Win32 Named Pipe IPC server/client handshake and command round-trip (M8)") {
    const std::wstring testPipe = L"\\\\.\\pipe\\slw_ipc_unit_test_pipe";
    slw::ipc::PipeServer server;
    std::string lastLoadedMap;

    auto startRes = server.Start([&](const slw::ipc::Frame& req) -> slw::ipc::Frame {
        if (req.msgType == slw::ipc::MsgType::LoadMap) {
            auto p = slw::ipc::DeserializeLoadMap(req.payload);
            if (p) {
                lastLoadedMap = p->mapName;
                return slw::ipc::Frame{
                    slw::ipc::MsgType::Ack,
                    slw::ipc::kFlagResponse,
                    slw::ipc::SerializeAck({ "Loaded " + p->mapName })
                };
            }
        }
        return slw::ipc::Frame{
            slw::ipc::MsgType::Error,
            slw::ipc::kFlagResponse | slw::ipc::kFlagError,
            slw::ipc::SerializeError({ 1u, "Unhandled" })
        };
    }, testPipe, "0.2.0-test");
    REQUIRE(startRes.has_value());

    // Give server thread a moment to create the pipe instance.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    slw::ipc::PipeClient client;
    REQUIRE(client.Connect(testPipe, 2000u).has_value());
    CHECK(client.IsConnected());
    CHECK(client.DaemonVersion() == "0.2.0-test");

    // Ping -> Pong
    auto pong = client.SendRequest(slw::ipc::MsgType::Ping);
    REQUIRE(pong.has_value());
    CHECK(pong->msgType == slw::ipc::MsgType::Pong);

    // LoadMap -> Ack
    auto lmResp = client.SendRequest(
        slw::ipc::MsgType::LoadMap,
        slw::ipc::SerializeLoadMap({ "background04", false }));
    REQUIRE(lmResp.has_value());
    CHECK(lmResp->msgType == slw::ipc::MsgType::Ack);
    auto ack = slw::ipc::DeserializeAck(lmResp->payload);
    REQUIRE(ack.has_value());
    CHECK(ack->message == "Loaded background04");
    CHECK(lastLoadedMap == "background04");

    client.Disconnect();
    server.Stop();
    CHECK(!server.IsRunning());
}
#endif
