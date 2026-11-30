// Reusable ONNX Runtime image→text autoregressive inference, C++17 CPU.
#include <onnxruntime_cxx_api.h>
#include <sys/resource.h>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <numeric>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kSide = 32;
constexpr int kSequence = 12;
std::string digest_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("missing model file");
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!md || EVP_DigestInit_ex(md.get(), EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("SHA256 init failed");
    std::array<char, 65536> bytes{};
    while (input) {
        input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (input.gcount() > 0 && EVP_DigestUpdate(
                md.get(), bytes.data(), static_cast<std::size_t>(input.gcount())) != 1)
            throw std::runtime_error("SHA256 update failed");
    }
    if (input.bad()) throw std::runtime_error("model read error");
    std::array<unsigned char, EVP_MAX_MD_SIZE> hash{};
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(md.get(), hash.data(), &length) != 1 || length != 32)
        throw std::runtime_error("SHA256 finalize failed");
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < length; ++i)
        stream << std::setw(2) << static_cast<int>(hash[i]);
    return stream.str();
}

std::vector<float> read_image(const std::string& filename) {
    cv::Mat image = cv::imread(filename, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("could not decode image");
    cv::Mat resized, rgb;
    cv::resize(image, resized, cv::Size(kSide, kSide), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    std::vector<float> pixels(3 * kSide * kSide);
    for (int row = 0; row < kSide; ++row) {
        for (int col = 0; col < kSide; ++col) {
            auto sample = rgb.at<cv::Vec3b>(row, col);
            for (int channel = 0; channel < 3; ++channel)
                pixels[static_cast<std::size_t>(
                    channel * kSide * kSide + row * kSide + col)] =
                        static_cast<float>(sample[channel]) / 255.0F;
        }
    }
    return pixels;
}

struct Captioner {
    explicit Captioner(const std::string& directory)
        : root(directory),
          metadata(load_manifest()),
          env(ORT_LOGGING_LEVEL_WARNING, "cv9x-captioner"),
          session(env, (root / "captioner.onnx").c_str(), options()) {
        input_image_name = session.GetInputNameAllocated(0, allocator).get();
        input_prefix_name = session.GetInputNameAllocated(1, allocator).get();
        output_name = session.GetOutputNameAllocated(0, allocator).get();
        vocab = metadata.at("vocab").get<std::vector<std::string>>();
    }
    static Ort::SessionOptions options() {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        return opts;
    }
    nlohmann::json load_manifest() const {
        std::ifstream input(root / "manifest.json");
        if (!input) throw std::runtime_error("missing manifest");
        nlohmann::json manifest;
        input >> manifest;
        if (manifest.at("schema_version") != 1 ||
            manifest.at("model_type") != "cnn-gru-captioner" ||
            manifest.at("image_shape") != nlohmann::json::array({1, 3, 32, 32}) ||
            manifest.at("prefix_shape") != nlohmann::json::array({1, 12}) ||
            manifest.at("pad") != 0 || manifest.at("bos") != 1 ||
            manifest.at("eos") != 2 || manifest.at("max_len") != 12 ||
            manifest.at("image_preprocessing") !=
                "RGB resize bilinear 32x32, NCHW float32 /255")
            throw std::runtime_error("incompatible captioner manifest");
        const auto words = manifest.at("vocab").get<std::vector<std::string>>();
        if (words.size() < 4 || words[0] != "<pad>" ||
            words[1] != "<bos>" || words[2] != "<eos>" || words[3] != "<unk>")
            throw std::runtime_error("invalid vocabulary");
        if (manifest.at("model_sha256").get<std::string>() !=
            digest_file(root / "captioner.onnx"))
            throw std::runtime_error("captioner model SHA256 mismatch");
        return manifest;
    }
    std::string caption(const std::string& image_path) {
        auto pixels = read_image(image_path);
        std::array<int64_t, kSequence> prefix{};
        prefix[0] = 1;
        std::array<int64_t, 4> image_shape{1, 3, kSide, kSide};
        std::array<int64_t, 2> text_shape{1, kSequence};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto image = Ort::Value::CreateTensor<float>(
            memory, pixels.data(), pixels.size(), image_shape.data(), image_shape.size());
        std::vector<std::string> words;
        const char* inputs[] = {input_image_name.c_str(), input_prefix_name.c_str()};
        const char* outputs[] = {output_name.c_str()};
        for (int step = 0; step < kSequence - 1; ++step) {
            auto tokens = Ort::Value::CreateTensor<int64_t>(
                memory, prefix.data(), prefix.size(), text_shape.data(), text_shape.size());
            std::array<Ort::Value, 2> tensors{std::move(image), std::move(tokens)};
            auto result = session.Run(
                Ort::RunOptions{nullptr}, inputs, tensors.data(), tensors.size(), outputs, 1);
            image = std::move(tensors[0]);
            const auto shape = result.front().GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[1] != kSequence ||
                shape[2] != static_cast<int64_t>(vocab.size()))
                throw std::runtime_error("incompatible decoder output shape");
            const float* logits = result.front().GetTensorData<float>();
            const std::size_t offset = static_cast<std::size_t>(step) * vocab.size();
            int best = 0;
            for (std::size_t token = 1; token < vocab.size(); ++token)
                if (logits[offset + token] > logits[offset + static_cast<std::size_t>(best)])
                    best = static_cast<int>(token);
            prefix[static_cast<std::size_t>(step + 1)] = best;
            if (best == 2) break;
            if (best > 3) words.push_back(vocab[static_cast<std::size_t>(best)]);
            else if (best == 3) words.push_back("<unk>");
        }
        std::string sentence;
        for (const auto& word : words) {
            if (!sentence.empty()) sentence += " ";
            sentence += word;
        }
        return sentence;
    }

    std::filesystem::path root;
    nlohmann::json metadata;
    Ort::Env env;
    Ort::Session session;
    Ort::AllocatorWithDefaultOptions allocator;
    std::string input_image_name, input_prefix_name, output_name;
    std::vector<std::string> vocab;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5 || std::string(argv[1]) != "--bundle" ||
            std::string(argv[3]) != "--image")
            throw std::invalid_argument("usage: cv9x_module33_onnx --bundle DIR --image PNG");
        Captioner model(argv[2]);
        constexpr int warmup = 2;
        constexpr int repeats = 10;
        for (int repeat = 0; repeat < warmup; ++repeat)
            (void)model.caption(argv[4]);
        std::vector<double> elapsed;
        std::string sentence;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            sentence = model.caption(argv[4]);
            const auto finish = std::chrono::steady_clock::now();
            elapsed.push_back(
                std::chrono::duration<double, std::milli>(finish - start).count());
        }
        std::sort(elapsed.begin(), elapsed.end());
        const auto percentile = [&](double fraction) {
            const double position = (elapsed.size() - 1) * fraction;
            const auto index = static_cast<std::size_t>(position);
            if (index + 1 == elapsed.size()) return elapsed.back();
            const double weight = position - static_cast<double>(index);
            return elapsed[index] * (1.0 - weight) + elapsed[index + 1] * weight;
        };
        struct rusage usage {};
        if (getrusage(RUSAGE_SELF, &usage) != 0)
            throw std::runtime_error("cannot read native process memory");
        std::cout << nlohmann::json({
            {"caption", sentence},
            {"backend", "onnxruntime_cpp_cpu"},
            {"benchmark", {
                {"warmup", warmup},
                {"repeats", repeats},
                {"latency_p50_ms", percentile(0.5)},
                {"latency_p95_ms", percentile(0.95)},
                {"latency_mean_ms",
                    std::accumulate(elapsed.begin(), elapsed.end(), 0.0) / repeats},
                {"peak_process_rss_kib", usage.ru_maxrss},
                {"scope", "warm-model image decode/preprocess, ONNX greedy decode"},
            }},
        }).dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Module 33 C++ inference: " << error.what() << '\n';
        return 1;
    }
}
