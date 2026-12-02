#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "bench-inputs.h"
#include "bench-utils.h"
#include "lfm2vl-inputs.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>


// --size names a folder under data/benchmarks/lfm2vl/, the same names as the vAi bench.
constexpr const char* modelSizes[] = { "450M", "1.6B", "3B" };

void usage(const char* argv0)
{
    fprintf(stderr, "usage: %s [N ...] [--size NAME] [--showText]\n", argv0);
    fprintf(stderr, "  N           text tokens after the image, one table row each (default: 128 256 512 1024 2048)\n");
    fprintf(stderr, "  --size      model folder under data/benchmarks/lfm2vl/ (default: %s), one of:", modelSizes[0]);
    for (const char* s : modelSizes)
        fprintf(stderr, " %s", s);
    fprintf(stderr, "\n");
    fprintf(stderr, "  --showText  print rep 0's generated text for the last length after the table\n");
}


[[noreturn]] void fail(const char* msg)
{
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}


// Silences llama.cpp's logging, as llama-bench does; BENCH_VERBOSE=1 brings it back.
void nullLog(ggml_log_level, const char*, void*) {}


// The GPUs llama.cpp offloads to (dedicated and integrated), picked from stdin the way eva's
// selector does for the vAi bench: EOF keeps the first.
ggml_backend_dev_t pickGpuDevice()
{
    std::vector<ggml_backend_dev_t> gpus;
    std::vector<std::string> names;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
    {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(d);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU)
        {
            gpus.push_back(d);
            names.push_back(ggml_backend_dev_description(d));
        }
    }
    if (gpus.empty())
        fail("no GPU found");
    return gpus[pickGpu(names)];
}


// The text of the first n tokens, which mtmd tokenizes again inside the template.
std::string tokensToText(const llama_vocab* vocab, const std::vector<llama_token>& tokens, int n)
{
    std::string text;
    std::vector<char> piece(256);
    for (int i = 0; i < n; ++i)
    {
        int len = llama_token_to_piece(vocab, tokens[i], piece.data(), (int32_t)piece.size(), 0, false);
        if (len < 0)
        {
            piece.resize(size_t(-len));
            len = llama_token_to_piece(vocab, tokens[i], piece.data(), (int32_t)piece.size(), 0, false);
        }
        if (len > 0)
            text.append(piece.data(), size_t(len));
    }
    return text;
}


int main(int argc, char** argv)
{
    if (!getenv("BENCH_VERBOSE"))
    {
        llama_log_set(nullLog, nullptr);
        mtmd_log_set(nullLog, nullptr);
    }

    constexpr int nGen = 128;     // decode tokens per timed run
    constexpr int nReps = 5;      // timed decode runs per length
    constexpr int nPPReps = 5;    // timed prefill runs per length
    constexpr int nWarmPre = 1;   // untimed prefills per length after the decode warm-up
    constexpr int nWarmGen = 8;   // untimed decode steps per length
    constexpr int nCtx = 4096;    // = the vAi bench's maxRuntimeContext
    constexpr int topK = 40;      // = vAi TopKSampling::Config::k
    constexpr uint32_t seed = 42;

    // N takes the first N tokens of llmParagraph in bench-inputs.h, after the image.
    bool showText = false;
    const char* sizeName = modelSizes[0];

    std::vector<int> lengths;
    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--showText"))
        {
            showText = true;
            continue;
        }
        if (!strcmp(argv[i], "--size"))
        {
            if (++i == argc)
            {
                fprintf(stderr, "error: --size needs a name\n");
                usage(argv[0]);
                return 1;
            }
            sizeName = argv[i];
            continue;
        }
        int n = 0;
        if (!parseInt(argv[i], n) || n <= 0)
        {
            usage(argv[0]);
            return 1;
        }
        lengths.push_back(n);
    }
    if (lengths.empty())
        lengths = { 128, 256, 512, 1024, 2048 };

    const char* size = nullptr;
    for (const char* s : modelSizes)
        if (!strcmp(s, sizeName))
        {
            size = s;
            break;
        }
    if (!size)
    {
        fprintf(stderr, "error: unknown --size '%s'\n", sizeName);
        usage(argv[0]);
        return 1;
    }
    const std::string modelDir = std::string(VAI_DATA_DIR "/benchmarks/lfm2vl/") + sizeName;
    const std::string modelPath = modelDir + "/model.gguf";
    const std::string mmprojPath = modelDir + "/mmproj.gguf";

    // No-op for a static llama.cpp; loads the backend plugins under GGML_BACKEND_DL.
    ggml_backend_load_all();
    llama_backend_init();

    ggml_backend_dev_t dev = pickGpuDevice();

    // llama.cpp keeps its input layer on the CPU by default and copies the embeddings to
    // the GPU each call. Moved to the GPU, where vAi runs them, as this is faster.
    const llama_model_tensor_buft_override overrides[] = {
        { "token_embd", ggml_backend_dev_buffer_type(dev) },
        { nullptr, nullptr },
    };

    ggml_backend_dev_t devices[2] = { dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.devices = devices;
    mparams.n_gpu_layers = 999;
    mparams.tensor_buft_overrides = overrides;

    // Load model
    printf("model: lfm2vl %s\n", sizeName);

    llama_model* model = llama_model_load_from_file(modelPath.c_str(), mparams);
    if (!model)
        fail("failed to load model");

    const llama_vocab* vocab = llama_model_get_vocab(model);

    // GPU sampler chain: top-k then softmax draw, T=1.0 like vAi. This backend sampling
    // API is [EXPERIMENTAL] in llama.h and may change between builds, hence the v0.8.0 pin.
    llama_sampler* chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(topK));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));

    llama_sampler_seq_config samplerCfg = { /*seq_id=*/0, chain };

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = nCtx;
    cparams.n_batch = nCtx;      // one llama_process per text chunk and per image
    cparams.n_ubatch = nCtx;     // one graph execution each, like vAi's one forward per piece
    cparams.n_outputs_max = 1;   // last position only, as vAi slices the last row before its lm head
    cparams.samplers = &samplerCfg;
    cparams.n_samplers = 1;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx)
        fail("failed to create context");

    // The vision tower on the same GPU.
    mtmd_context_params mtmdParams = mtmd_context_params_default();
    mtmdParams.use_gpu = true;
    mtmdParams.device = dev;
    mtmdParams.print_timings = false;
    mtmdParams.warmup = false;
    mtmd_context* mctx = mtmd_init_from_file(mmprojPath.c_str(), model, mtmdParams);
    if (!mctx || !mtmd_support_vision(mctx))
        fail("failed to load the vision projector (mmproj.gguf)");

    // The same image as the vAi bench.
    const std::vector<uint8_t> rgb = makeLfm2vlImage();
    mtmd_bitmap* bitmap = mtmd_bitmap_init(lfm2vlImageSize, lfm2vlImageSize, rgb.data());
    if (!bitmap)
        fail("failed to create the image bitmap");

    const char* paragraph = llmParagraph;
    std::vector<llama_token> paragraphTokens(strlen(paragraph) + 16);
    const int nParagraph = llama_tokenize(
        vocab,
        paragraph,
        (int32_t)strlen(paragraph),
        paragraphTokens.data(),
        (int32_t)paragraphTokens.size(),
        /*add_special=*/false,
        /*parse_special=*/false);
    if (nParagraph <= 0)
        fail("tokenization failed");
    paragraphTokens.resize(nParagraph);
    for (int n : lengths)
        if (n > nParagraph)
        {
            fprintf(stderr, "error: the paragraph has %d tokens, %d requested\n", nParagraph, n);
            return 1;
        }

    // One reused batch for decode, as the Gemma 3 bench does: positions continue from the
    // memory, the token is the only output.
    llama_batch_ext* batch = llama_batch_ext_init(ctx);

    auto sampled = [&]() -> llama_token {
        llama_synchronize(ctx);
        const llama_token next = llama_get_sampled_token_ith(ctx, -1);
        if (next == LLAMA_TOKEN_NULL)
            fail("backend sampling is inactive (chain fell back to CPU): "
                 "the GPU comparison against vAi would be apples to oranges");
        return next;
    };

    auto decodeOne = [&](llama_token tok) -> llama_token {
        const llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, true))
            fail("cannot add the token to the batch");
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            fail("llama_process failed (decode)");
        return sampled();
    };

    // The template around the image marker and the first n text tokens, cut into text and
    // image chunks by mtmd's LFM2 template.
    auto makeChunks = [&](int nText) {
        const std::string prompt =
            std::string(lfm2vlUserPrefix) + mtmd_default_marker() + tokensToText(vocab, paragraphTokens, nText) +
            lfm2vlAssistantSuffix;
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const mtmd_input_text text = { prompt.c_str(), prompt.size(), /*add_special=*/false, /*parse_special=*/true };
        const mtmd_bitmap* bitmaps[] = { bitmap };
        if (mtmd_tokenize(mctx, chunks, &text, bitmaps, 1))
            fail("multimodal tokenization failed");
        return chunks;
    };

    // A prefill: each text chunk in one llama_process, each image through the vision tower
    // and then its embedding rows into the decoder, as mtmd's helper (mtmd_helper_eval_chunks)
    // evaluates them. The helper itself is not linked: its object needs vendor-hash, which
    // the v0.8.0 install leaves out. data=false resets the cache metadata without clearing
    // the KV buffers, as vAi's resetCache() does.
    const int nEmbd = llama_model_n_embd_inp(model);
    auto prefillChunks = [&](const mtmd_input_chunks* chunks) -> llama_token {
        llama_memory_clear(llama_get_memory(ctx), /*data=*/false);
        llama_pos pos = 0;
        const size_t nChunks = mtmd_input_chunks_size(chunks);
        for (size_t c = 0; c < nChunks; ++c)
        {
            const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
            const bool last = c + 1 == nChunks;
            llama_batch_ext_clear(batch);
            int32_t idx = -1;
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT)
            {
                size_t n = 0;
                const llama_token* tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
                for (size_t i = 0; i < n; ++i, ++pos)
                {
                    idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
                    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos))
                        fail("cannot add a token to the batch");
                }
            }
            else
            {
                if (mtmd_encode_chunk(mctx, chunk))
                    fail("vision encoding failed");
                const float* embd = mtmd_get_output_embd(mctx);
                const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
                for (size_t i = 0; i < n; ++i, ++pos)
                {
                    const llama_embd row = { embd + i * size_t(nEmbd), 1, size_t(nEmbd) };
                    idx = llama_batch_ext_add_embd(batch, 0, row);
                    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos))
                        fail("cannot add an image row to the batch");
                }
            }
            // Logits once, at the prompt's last token, as the vAi graph does.
            if (last && !llama_batch_ext_set_output_logits(batch, idx, true))
                fail("cannot mark the last token as the output");

            const bool nonCausal =
                mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT &&
                mtmd_decode_use_non_causal(mctx, chunk);
            if (nonCausal)
                llama_set_causal_attn(ctx, false);
            const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (nonCausal)
                llama_set_causal_attn(ctx, true);
            if (rc)
                fail("llama_process failed (prefill)");
        }
        return sampled();
    };

    std::vector<llama_token> sanity;   // --showText: rep 0 of the last length, printed at the end
    int sanityLen = 0;

    // Warm-up at the longest length: pipeline creation, buffer allocation and the GPU
    // clock ramp are paid here instead of in the first row.
    {
        mtmd_input_chunks* chunks = makeChunks(*std::max_element(lengths.begin(), lengths.end()));
        llama_token tok = prefillChunks(chunks);
        for (int i = 0; i < nWarmGen; ++i)
            tok = decodeOne(tok);
        mtmd_input_chunks_free(chunks);
    }

    // The prompt column counts every prefilled token: the template, the image tokens and N.
    printLLMHeader(nGen, nReps, nPPReps);

    for (const int nText : lengths)
    {
        mtmd_input_chunks* chunks = makeChunks(nText);
        int nPrompt = 0;
        for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c)
            nPrompt += (int)mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks, c));
        if (nPrompt + nGen > nCtx)
            fail("prompt + generation exceeds the context");

        auto prefill = [&]() { return prefillChunks(chunks); };

        // Warm-up for this length. The last prefill seeds the decode that opens the timed
        // prefills.
        llama_token tok = prefill();   // seeds the cache the decode warm-up reads
        for (int i = 0; i < nWarmGen; ++i)
            tok = decodeOne(tok);

        for (int i = 0; i < nWarmPre; ++i)
            tok = prefill();

        std::vector<double> ppTps, tgTps;
        std::vector<llama_token> generated;

        // Each prefill follows a decode, as in generation, so it rebuilds its graph.
        // decodeOne() waits for the decode, keeping it out of the timed span.
        for (int rep = 0; rep < nPPReps; ++rep)
        {
            decodeOne(tok);

            double t0 = nowSec();
            tok = prefill();
            ppTps.push_back(nPrompt / (nowSec() - t0));
        }

        for (int rep = 0; rep < nReps; ++rep)
        {
            tok = prefill();

            bool keep = showText && rep == 0;
            if (keep)
                generated = { tok };

            double t1 = nowSec();
            for (int gen = 0; gen < nGen; ++gen)
            {
                tok = decodeOne(tok);
                if (keep)
                    generated.push_back(tok);
            }
            tgTps.push_back(nGen / (nowSec() - t1));
        }

        printLLMRow("llama.cpp", nPrompt, ppTps, tgTps);
        sanity = generated;
        sanityLen = nPrompt;
        mtmd_input_chunks_free(chunks);
    }

    if (showText)
    {
        printf("\n=== Generated Text (prompt=%d, rep 0) ===\n", sanityLen);
        printf("%s\n", tokensToText(vocab, sanity, (int)sanity.size()).c_str());
    }

    llama_batch_ext_free(batch);
    mtmd_bitmap_free(bitmap);
    mtmd_free(mctx);
    llama_free(ctx);
    llama_sampler_free(chain);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
