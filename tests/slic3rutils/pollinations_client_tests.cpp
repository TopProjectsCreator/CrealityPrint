#include <catch2/catch.hpp>

#include "slic3r/Utils/PollinationsClient.hpp"

#include <atomic>
#include <memory>

TEST_CASE("Pollinations 3D URLs select per-feature models images resolution and seed without keys in query", "[Pollinations]")
{
    Slic3r::Pollinations::Config3D config;
    config.prompt = "a printable bracket";
    config.model = "hyper3d/rodin-2.5";
    config.base_url = "https://gen.pollinations.ai/";
    config.seed = 42;

    const std::string url = Slic3r::Pollinations::Build3DUrl(config);
    CHECK(url.find("https://gen.pollinations.ai/3d/a%20printable%20bracket?") == 0);
    CHECK(url.find("model=hyper3d%2Frodin-2.5") != std::string::npos);
    CHECK(url.find("seed=42") != std::string::npos);
    CHECK(url.find("key=") == std::string::npos);
    CHECK(url.find("Authorization") == std::string::npos);

    config.model = "microsoft/trellis-2";
    config.image_urls = {"https://example.com/reference.png"};
    config.resolution = "high";
    const std::string image_to_3d = Slic3r::Pollinations::Build3DUrl(config);
    CHECK(image_to_3d.find("model=microsoft%2Ftrellis-2") != std::string::npos);
    CHECK(image_to_3d.find("resolution=high") != std::string::npos);
    CHECK(image_to_3d.find("image=https%3A%2F%2Fexample.com%2Freference.png") != std::string::npos);
}

TEST_CASE("Pollinations validates GLB output scrubs secrets and rejects insecure endpoints", "[Pollinations]")
{
    std::string glb(20, '\0');
    glb[0] = 'g'; glb[1] = 'l'; glb[2] = 'T'; glb[3] = 'F';
    glb[4] = 2; // GLB version 2 little endian
    glb[8] = 20; // total length little endian
    CHECK(Slic3r::Pollinations::IsGlb(glb));
    CHECK(!Slic3r::Pollinations::IsGlb("not a model"));
    CHECK(!Slic3r::Pollinations::IsGlb(glb.substr(0, 12)));

    const std::string secret = "pollinations-secret";
    const std::string scrubbed = Slic3r::Pollinations::ScrubSecret("Bearer abc123 " + secret, secret);
    CHECK(scrubbed.find(secret) == std::string::npos);
    CHECK(scrubbed.find("abc123") == std::string::npos);

    Slic3r::Pollinations::Config3D config;
    config.api_key = secret;
    config.model = "hyper3d/rodin-2.5";
    config.prompt = "test";
    config.base_url = "http://example.com"; // non-loopback HTTP cannot receive a bearer key
    const auto result = Slic3r::Pollinations::Generate3D(config);
    CHECK(!result.success);
    CHECK(result.error.find(secret) == std::string::npos);
}

TEST_CASE("Pollinations polling honors cancellation without network access", "[Pollinations]")
{
    Slic3r::Pollinations::Config3D config;
    config.api_key = "test-key";
    config.cancel_flag = std::make_shared<std::atomic<bool>>(true);
    const auto result = Slic3r::Pollinations::Poll3D(config, "https://example.com/model.glb", 3, 0);
    CHECK(!result.success);
    CHECK(result.error.find("cancelled") != std::string::npos);
}
