#include "transformer_engine.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

namespace {

int parse_int_arg(const char* s, int lo, int hi, const char* flag) {
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
        std::fprintf(stderr, "[ARG ERROR] %s=%s out of range [%d, %d]\n", flag, s, lo, hi);
        std::exit(static_cast<int>(engine::ErrorCode::INVALID_ARGUMENT));
    }
    return static_cast<int>(v);
}

float parse_pos_float(const char* s, float lo, float hi, const char* flag) {
    errno = 0;
    char* end = nullptr;
    double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) {
        std::fprintf(stderr, "[ARG ERROR] %s=%s out of range [%g, %g]\n", flag, s, lo, hi);
        std::exit(static_cast<int>(engine::ErrorCode::INVALID_ARGUMENT));
    }
    return static_cast<float>(v);
}

std::string safe_csv(const std::string& raw) {
    std::string out;
    if (!raw.empty() && (raw[0] == '=' || raw[0] == '+' || raw[0] == '-' || raw[0] == '@')) out.push_back('\'');
    for (char c : raw) out.push_back((c == ',' || c == '"' || c == '\n' || c == '\r') ? ';' : c);
    return out;
}

void append_ablation_csv(const std::string& ext_csv, const std::string& gpu_label,
                         int vocab, double naive_ms, double opt_ms, double speedup) {
    if (ext_csv.empty()) return;
    bool exists = false;
    {
        std::ifstream f(ext_csv);
        exists = f.good() && f.peek() != std::ifstream::traits_type::eof();
    }
    std::ofstream out(ext_csv, std::ios::app);
    if (!out) return;
    if (!exists) {
        out << "date,gpu,cuda,kernel,dtype,input_shape,ms,gbps,tflops,max_abs_err,max_rel_err,speedup,notes\n";
    }
    std::time_t t = std::time(nullptr);
    char dbuf[32];
    std::strftime(dbuf, sizeof(dbuf), "%Y-%m-%d", std::gmtime(&t));
    std::string shape = "vocab" + std::to_string(vocab);
    std::string safe_gpu = safe_csv(gpu_label);
    out << dbuf << "," << safe_gpu << ",see_env_json,argmax_naive_d2h,fp32," << shape << ","
        << naive_ms << ",0,0,0,0,1.0,malloc_per_step+full_d2h+cpu_argmax\n";
    out << dbuf << "," << safe_gpu << ",see_env_json,argmax_gpu_reuse,fp32," << shape << ","
        << opt_ms << ",0,0,0,0," << speedup << ",reused_buf+gpu_argmax+4B_d2h\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "cpu", ext_csv, gpu_label = "unknown";
    engine::TransformerConfig cfg;
    engine::AblationFlags flags;
    int prompt_len = 8, gen_steps = 8, ablate_vocab = 32000, ablate_steps = 128;
    float tol_abs = 1e-4f;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) mode = argv[++i];
        else if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) cfg.num_layers = parse_int_arg(argv[++i], 1, 64, "--layers");
        else if (!std::strcmp(argv[i], "--hidden") && i + 1 < argc) cfg.hidden_dim = parse_int_arg(argv[++i], 2, 16384, "--hidden");
        else if (!std::strcmp(argv[i], "--ffn") && i + 1 < argc) cfg.intermediate_size = parse_int_arg(argv[++i], 1, 65536, "--ffn");
        else if (!std::strcmp(argv[i], "--n-heads") && i + 1 < argc) cfg.num_q_heads = parse_int_arg(argv[++i], 1, 256, "--n-heads");
        else if (!std::strcmp(argv[i], "--n-kv-heads") && i + 1 < argc) cfg.num_kv_heads = parse_int_arg(argv[++i], 1, 256, "--n-kv-heads");
        else if (!std::strcmp(argv[i], "--head-dim") && i + 1 < argc) cfg.head_dim = parse_int_arg(argv[++i], 2, 512, "--head-dim");
        else if (!std::strcmp(argv[i], "--vocab") && i + 1 < argc) cfg.vocab_size = parse_int_arg(argv[++i], 2, 262144, "--vocab");
        else if (!std::strcmp(argv[i], "--max-seq") && i + 1 < argc) cfg.max_seq_len = parse_int_arg(argv[++i], 1, 32768, "--max-seq");
        else if (!std::strcmp(argv[i], "--prompt-len") && i + 1 < argc) prompt_len = parse_int_arg(argv[++i], 1, 16384, "--prompt-len");
        else if (!std::strcmp(argv[i], "--gen-steps") && i + 1 < argc) gen_steps = parse_int_arg(argv[++i], 1, 16384, "--gen-steps");
        else if (!std::strcmp(argv[i], "--ablate-vocab") && i + 1 < argc) ablate_vocab = parse_int_arg(argv[++i], 16, 262144, "--ablate-vocab");
        else if (!std::strcmp(argv[i], "--ablate-steps") && i + 1 < argc) ablate_steps = parse_int_arg(argv[++i], 1, 10000, "--ablate-steps");
        else if (!std::strcmp(argv[i], "--tol-abs") && i + 1 < argc) tol_abs = parse_pos_float(argv[++i], 1e-9f, 1.0f, "--tol-abs");
        else if (!std::strcmp(argv[i], "--ext-csv") && i + 1 < argc) ext_csv = argv[++i];
        else if (!std::strcmp(argv[i], "--gpu-label") && i + 1 < argc) gpu_label = argv[++i];
    }

    if (!cfg.valid() || prompt_len + gen_steps > cfg.max_seq_len) {
        std::fprintf(stderr, "[ERROR] Invalid TransformerConfig or prompt+gen exceeds max_seq_len\n");
        return static_cast<int>(engine::ErrorCode::INVALID_ARGUMENT);
    }

    std::vector<int> prompt;
    for (int i = 0; i < prompt_len; ++i) prompt.push_back((i * 7 + 1) % cfg.vocab_size);
    auto weights = engine::init_deterministic_weights(cfg, 2026);

    if (mode == "cpu") {
        engine::LlamaEngine eng(cfg, weights, engine::make_cpu_backend());
        std::vector<int> toks; std::vector<float> logits; engine::StepMetrics m;
        auto st = eng.generate(prompt, gen_steps, flags, toks, logits, m);
        if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return static_cast<int>(st.code); }
        std::printf("[ENGINE cpu] layers=%d hidden=%d q/kv=%d/%d prompt=%d gen=%d prefill=%.2fms decode=%.2fms/tok kv_util=%.1f%%\n",
                    m.layers_executed, cfg.hidden_dim, cfg.num_q_heads, cfg.num_kv_heads,
                    prompt_len, m.tokens_generated, m.prefill_ms, m.decode_ms_per_tok, m.kv_utilization * 100.0);
        return 0;
    }

#if defined(ENGINE_USE_CUDA) || defined(ENGINE_USE_MACA)
    if (mode == "gpu" || mode == "verify") {
        engine::LlamaEngine gpu_eng(cfg, weights, engine::make_gpu_backend());
        std::vector<int> g_toks; std::vector<float> g_logits; engine::StepMetrics gm;
        auto gs = gpu_eng.generate(prompt, gen_steps, flags, g_toks, g_logits, gm);
        if (!gs.ok()) { std::fprintf(stderr, "[ERROR] GPU: %s\n", gs.message.c_str()); return static_cast<int>(gs.code); }

        std::printf("[ENGINE %s] layers=%d hidden=%d q/kv=%d/%d prefill=%.2fms decode=%.2fms/tok kv_util=%.1f%%\n",
                    gpu_eng.backend_name(), gm.layers_executed, cfg.hidden_dim,
                    cfg.num_q_heads, cfg.num_kv_heads, gm.prefill_ms, gm.decode_ms_per_tok,
                    gm.kv_utilization * 100.0);

        if (mode == "verify") {
            engine::LlamaEngine cpu_eng(cfg, weights, engine::make_cpu_backend());
            std::vector<int> c_toks; std::vector<float> c_logits; engine::StepMetrics cm;
            auto cs = cpu_eng.generate(prompt, gen_steps, flags, c_toks, c_logits, cm);
            if (!cs.ok()) { std::fprintf(stderr, "[ERROR] CPU: %s\n", cs.message.c_str()); return static_cast<int>(cs.code); }
            double max_abs = 0.0;
            for (size_t i = 0; i < c_logits.size(); ++i) {
                if (!std::isfinite(c_logits[i]) || !std::isfinite(g_logits[i])) {
                    std::fprintf(stderr, "[ERROR] Non-finite logits detected during CPU/GPU verify\n");
                    return static_cast<int>(engine::ErrorCode::NUMERICAL_NAN);
                }
                double d = std::fabs(double(c_logits[i]) - double(g_logits[i]));
                if (d > max_abs) max_abs = d;
            }
            bool tok_ok = (c_toks == g_toks);
            std::printf("[VERIFY CPU vs GPU] max_abs_logits=%.3e tokens_match=%s\n",
                        max_abs, tok_ok ? "YES" : "NO");
            if (!tok_ok || max_abs > tol_abs) {
                return static_cast<int>(engine::ErrorCode::VERIFY_MISMATCH);
            }
        }

        engine::ArgmaxAblationStats ab;
        auto as = engine::run_gpu_argmax_ablation(ablate_vocab, ablate_steps, 16, ab);
        if (!as.ok()) { std::fprintf(stderr, "[ERROR] Ablation: %s\n", as.message.c_str()); return static_cast<int>(as.code); }
        std::printf("[ABLATION ARGMAX+REUSE] vocab=%d steps=%d naive=%.4f ms/step opt=%.4f ms/step speedup=%.2fx (tok=%d)\n",
                    ablate_vocab, ablate_steps, ab.naive_ms_per_step, ab.opt_ms_per_step, ab.speedup, ab.token_opt);
        append_ablation_csv(ext_csv, gpu_label, ablate_vocab, ab.naive_ms_per_step, ab.opt_ms_per_step, ab.speedup);
        return 0;
    }
#else
    std::fprintf(stderr, "[INFO] Built without ENGINE_USE_CUDA/ENGINE_USE_MACA; mode=%s unavailable.\n", mode.c_str());
    return 0;
#endif
    return static_cast<int>(engine::ErrorCode::INVALID_ARGUMENT);
}
