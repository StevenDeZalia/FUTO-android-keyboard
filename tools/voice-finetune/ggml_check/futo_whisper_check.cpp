// Fork addition: desktop harness that runs a GGML Whisper model through the *same* whisper.cpp
// revision and the *same* decoding parameters as the keyboard (see
// native/jni/org_futo_voiceinput_WhisperGGML.cpp), so a fine-tuned model can be checked for
// load compatibility, short-dictation behaviour and hallucinations before copying it to a phone.
//
// Usage: futo_whisper_check MODEL.bin LANG FILE.wav [FILE.wav ...]
// Prints one line per file: <path>\t<transcript>   (LANG may be "auto")
// Input WAVs must be 16 kHz mono 16-bit PCM (the format the keyboard exports).

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

#include "ggml/whisper.h"

static bool read_wav(const char *path, std::vector<float> &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char riff[4]; f.read(riff, 4);
    if (std::strncmp(riff, "RIFF", 4) != 0) return false;
    f.seekg(12);
    int channels = 0, rate = 0, bits = 0;
    while (f) {
        char id[4]; uint32_t size = 0;
        f.read(id, 4); f.read(reinterpret_cast<char *>(&size), 4);
        if (!f) break;
        if (std::strncmp(id, "fmt ", 4) == 0) {
            std::vector<char> fmt(size); f.read(fmt.data(), size);
            channels = *reinterpret_cast<uint16_t *>(&fmt[2]);
            rate = *reinterpret_cast<uint32_t *>(&fmt[4]);
            bits = *reinterpret_cast<uint16_t *>(&fmt[14]);
        } else if (std::strncmp(id, "data", 4) == 0) {
            if (channels != 1 || rate != 16000 || bits != 16) {
                fprintf(stderr, "%s: expected 16 kHz mono 16-bit, got %d ch %d Hz %d bit\n", path, channels, rate, bits);
                return false;
            }
            std::vector<int16_t> pcm(size / 2);
            f.read(reinterpret_cast<char *>(pcm.data()), size);
            out.resize(pcm.size());
            for (size_t i = 0; i < pcm.size(); i++) out[i] = pcm[i] / 32768.0f;
            return true;
        } else {
            f.seekg(size, std::ios::cur);
        }
    }
    return false;
}

// Mirrors WhisperGGML_infer(): beam search 5, dynamic audio_ctx, no timestamps for < 25 s.
static std::string infer(whisper_context *ctx, const std::vector<float> &samples, const char *lang) {
    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    p.print_progress = false; p.print_realtime = false; p.print_special = false; p.print_timestamps = false;
    p.max_tokens = 256;
    p.n_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    p.audio_ctx = std::max(160, std::min(1500, (int)std::ceil((double)samples.size() / 320.0) + 32));
    p.temperature_inc = 0.0f;
    p.beam_search.beam_size = 5;
    p.greedy.best_of = 5;
    p.suppress_blank = false;
    p.suppress_non_speech_tokens = true;
    p.no_timestamps = samples.size() < 16000 * 25;
    p.language = (std::strcmp(lang, "auto") == 0) ? nullptr : lang;
    p.initial_prompt = "";

    if (whisper_full(ctx, p, samples.data(), (int)samples.size()) != 0) return "<error>";

    std::string out;
    const int n = whisper_full_n_segments(ctx);
    for (int i = 0; i < n; i++) {
        std::string seg = whisper_full_get_segment_text(ctx, i);
        if (seg == " you" && i == n - 1) continue; // same filter as the keyboard
        out += seg;
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.bin LANG FILE.wav [FILE.wav ...]\n", argv[0]);
        return 2;
    }
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context *ctx = whisper_init_from_file_with_params(argv[1], cp);
    if (!ctx) {
        fprintf(stderr, "FAILED to load %s with the keyboard's whisper.cpp revision\n", argv[1]);
        return 1;
    }
    for (int i = 3; i < argc; i++) {
        std::vector<float> s;
        if (!read_wav(argv[i], s)) { printf("%s\t<unreadable>\n", argv[i]); continue; }
        std::string text = infer(ctx, s, argv[2]);
        for (auto &c : text) if (c == '\t' || c == '\n') c = ' ';
        printf("%s\t%s\n", argv[i], text.c_str());
        fflush(stdout);
    }
    whisper_free(ctx);
    return 0;
}
