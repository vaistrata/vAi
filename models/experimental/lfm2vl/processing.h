/*=============================================================================
  Written by   zzennllee@gmail.com
  Processing   LFM2-VL image input, the host side of NaFlex: the port of
               HuggingFace's Lfm2VlImageProcessor (transformers 5, which the
               checkpoints were saved with) and of the prompt layout
               Lfm2VlProcessor puts around an image.
               Its resizes are bit-exact with the torchvision calls it makes.

  The resizes live here rather than in ImageProcessor: NaFlex resizes to any
  width and height, a multiple of 32 each, and the 3B resamples bicubic, where
  ImageProcessor resizes to a square, bilinear. Decoding the file is
  ImageProcessor's.
=============================================================================*/

#ifndef EXPERIMENTAL_LFM2VL_PROCESSING_H
#define EXPERIMENTAL_LFM2VL_PROCESSING_H

#include "vai/utils/image-processor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>


namespace model::experimental::lfm2vl {


/////////////////////////////////////////////////////////////////////////////////////////
// ProcessorConfig - processor_config.json
/////////////////////////////////////////////////////////////////////////////////////////
// processor_config.json's "resample": PIL's codes, 2 bilinear, 3 bicubic.
enum class Resample { Bilinear = 2, Bicubic = 3 };

// processor_config.json: how an image is cut into the views the tower takes. It
// keeps its own patchSize and downsample, as the HF file does; they must equal
// the vision tower's.
struct ProcessorConfig
{
    Resample resample = Resample::Bilinear;
    uint32_t patchSize = 16;           // encoder_patch_size
    uint32_t downsample = 2;           // downsample_factor: one image token per f x f patches
    uint32_t minImageTokens = 64;      // a small image is enlarged up to this many tokens
    uint32_t maxImageTokens = 256;     // a larger one is shrunk down to this many
    float maxPixelsTolerance = 2.0f;   // past maxImageTokens times this, the image is tiled
    bool doImageSplitting = true;
    uint32_t tileSize = 512;
    uint32_t minTiles = 2;
    uint32_t maxTiles = 10;
    bool useThumbnail = true;   // a tiled image also goes in whole, shrunk

    uint32_t unit() const { return patchSize * downsample; }   // pixels per image token, per side
};


/////////////////////////////////////////////////////////////////////////////////////////
// Resampling - torch's antialiased bilinear and bicubic
//
// One output sample is a filter-weighted mean of the source samples under it:
// a tent (bilinear) or Keys' cubic with a = -0.5 (bicubic). The filter widens
// with the shrink factor, so a shrink averages every source sample it covers;
// growing, it is plain half-pixel interpolation. Rows and columns resample
// separately, the columns first.
/////////////////////////////////////////////////////////////////////////////////////////
struct ResampleTaps
{
    uint32_t first;                // the first source sample
    std::vector<double> weights;   // one per source sample from `first`, summing to 1
};

inline double resampleFilter(Resample mode, double x)
{
    x = std::abs(x);
    if (mode == Resample::Bilinear)
        return std::max(0.0, 1.0 - x);
    constexpr double a = -0.5;
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

inline std::vector<ResampleTaps> resampleTaps(uint32_t src, uint32_t dst, Resample mode = Resample::Bilinear)
{
    const double scale = double(src) / dst;
    const double radius = mode == Resample::Bilinear ? 1.0 : 2.0;   // the filter's half width
    const double support = radius * std::max(1.0, scale);
    const double invScale = scale >= 1.0 ? 1.0 / scale : 1.0;

    std::vector<ResampleTaps> taps(dst);
    for (uint32_t i = 0; i < dst; ++i)
    {
        const double center = scale * (i + 0.5);
        // NOLINTNEXTLINE(bugprone-incorrect-roundings): truncating x + 0.5, as torchvision's antialias resize does
        const int64_t first = std::max<int64_t>(int64_t(center - support + 0.5), 0);
        // NOLINTNEXTLINE(bugprone-incorrect-roundings): truncating x + 0.5, as torchvision's antialias resize does
        const int64_t last = std::min<int64_t>(int64_t(center + support + 0.5), src);

        double sum = 0.0;
        for (int64_t j = first; j < last; ++j)
        {
            const double w = resampleFilter(mode, (j - center + 0.5) * invScale);
            taps[i].weights.push_back(w);
            sum += w;
        }
        for (double& w : taps[i].weights)
            w = sum != 0.0 ? w / sum : 0.0;
        taps[i].first = uint32_t(first);
    }
    return taps;
}


// A [srcH, srcW, D] grid of floats resized to [dstH, dstW, D], as
// F.interpolate(mode="bilinear", align_corners=False, antialias=True) does.
inline std::vector<float> resizeGrid(
    const float* src, uint32_t srcH, uint32_t srcW, uint32_t D, uint32_t dstH, uint32_t dstW)
{
    const auto cols = resampleTaps(srcW, dstW);
    const auto rows = resampleTaps(srcH, dstH);

    std::vector<float> tmp(size_t(srcH) * dstW * D, 0.0f);
    for (uint32_t y = 0; y < srcH; ++y)
        for (uint32_t x = 0; x < dstW; ++x)
        {
            float* o = tmp.data() + (size_t(y) * dstW + x) * D;
            for (size_t j = 0; j < cols[x].weights.size(); ++j)
            {
                const float w = float(cols[x].weights[j]);
                const float* s = src + (size_t(y) * srcW + cols[x].first + j) * D;
                for (uint32_t d = 0; d < D; ++d)
                    o[d] += w * s[d];
            }
        }

    std::vector<float> out(size_t(dstH) * dstW * D, 0.0f);
    for (uint32_t y = 0; y < dstH; ++y)
        for (size_t j = 0; j < rows[y].weights.size(); ++j)
        {
            const float w = float(rows[y].weights[j]);
            const float* s = tmp.data() + size_t(rows[y].first + j) * dstW * D;
            float* o = out.data() + size_t(y) * dstW * D;
            for (size_t k = 0; k < size_t(dstW) * D; ++k)
                o[k] += w * s[k];
        }
    return out;
}


// An RGB [H, W, 3] uint8 image resized, the way torch resamples uint8: each
// pass's weights are fixed-point at the widest precision whose largest weight
// still fits an int16 (rounded away from zero, as bicubic has negative lobes),
// and each pass clamps back to a byte. An axis whose size does not change is
// not resampled at all.
inline std::vector<uint8_t> resizeImage(
    const std::vector<uint8_t>& rgb, uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH,
    Resample mode = Resample::Bilinear)
{
    struct FixedTaps
    {
        uint32_t first;
        std::vector<int32_t> weights;
    };
    struct FixedPass
    {
        std::vector<FixedTaps> taps;
        uint32_t precision;
    };

    auto fixedPass = [mode](uint32_t src, uint32_t dst) {
        const auto taps = resampleTaps(src, dst, mode);
        double wMax = 0.0;
        for (const auto& t : taps)
            for (double w : t.weights)
                wMax = std::max(wMax, w);

        FixedPass pass;
        for (pass.precision = 0; pass.precision < 22; ++pass.precision)
            // NOLINTNEXTLINE(bugprone-incorrect-roundings): truncating 0.5 + x, as PIL's precision search does
            if (int32_t(0.5 + wMax * double(1 << (pass.precision + 1))) >= (1 << 15))
                break;

        for (const auto& t : taps)
        {
            FixedTaps& f = pass.taps.emplace_back(FixedTaps{ t.first, {} });
            for (double w : t.weights)
            {
                const double v = w * double(1 << pass.precision);
                f.weights.push_back(int32_t(v < 0.0 ? v - 0.5 : v + 0.5));
            }
        }
        return pass;
    };

    // The weights sum to 2^precision <= 2^22, so a byte-weighted sum fits int32.
    auto toByte = [](int32_t acc, uint32_t precision) {
        return uint8_t(std::clamp<int32_t>(acc >> precision, 0, 255));
    };

    // Columns: per output pixel, its taps along the source row.
    std::vector<uint8_t> wide;   // [srcH, dstW, 3]
    if (dstW != srcW)
    {
        const FixedPass pass = fixedPass(srcW, dstW);
        const int32_t half = int32_t(1) << (pass.precision - 1);
        wide.resize(size_t(srcH) * dstW * 3);
        for (uint32_t y = 0; y < srcH; ++y)
        {
            const uint8_t* row = rgb.data() + size_t(y) * srcW * 3;
            uint8_t* o = wide.data() + size_t(y) * dstW * 3;
            for (uint32_t x = 0; x < dstW; ++x)
            {
                const FixedTaps& t = pass.taps[x];
                const uint8_t* s = row + size_t(t.first) * 3;
                int32_t r = half, g = half, b = half;
                for (size_t j = 0; j < t.weights.size(); ++j, s += 3)
                {
                    r += s[0] * t.weights[j];
                    g += s[1] * t.weights[j];
                    b += s[2] * t.weights[j];
                }
                o[x * 3 + 0] = toByte(r, pass.precision);
                o[x * 3 + 1] = toByte(g, pass.precision);
                o[x * 3 + 2] = toByte(b, pass.precision);
            }
        }
    }
    const std::vector<uint8_t>& src = dstW != srcW ? wide : rgb;

    if (dstH == srcH)
        return src;

    // Rows: per output row, a weighted sum of whole source rows.
    const FixedPass pass = fixedPass(srcH, dstH);
    const int32_t half = int32_t(1) << (pass.precision - 1);
    const size_t rowLen = size_t(dstW) * 3;
    std::vector<uint8_t> out(dstH * rowLen);
    std::vector<int32_t> acc(rowLen);
    for (uint32_t y = 0; y < dstH; ++y)
    {
        const FixedTaps& t = pass.taps[y];
        std::fill(acc.begin(), acc.end(), half);
        for (size_t j = 0; j < t.weights.size(); ++j)
        {
            const uint8_t* s = src.data() + (t.first + j) * rowLen;
            const int32_t w = t.weights[j];
            for (size_t k = 0; k < rowLen; ++k)
                acc[k] += s[k] * w;
        }
        uint8_t* o = out.data() + y * rowLen;
        for (size_t k = 0; k < rowLen; ++k)
            o[k] = toByte(acc[k], pass.precision);
    }
    return out;
}


/////////////////////////////////////////////////////////////////////////////////////////
// ImageView - one image the vision tower takes: the whole picture, a tile, or
// the thumbnail that follows the tiles
//
// patches is [gridH, gridW, P * P * 3], one row per patch, its pixels in
// (ph, pw, c) order and scaled to [-1, 1], HF's pixel_values without the padding.
// marker is the text the prompt puts right ahead of the view.
/////////////////////////////////////////////////////////////////////////////////////////
struct ImageView
{
    uint32_t gridH, gridW;   // patches per side
    std::vector<float> patches;
    std::string marker;

    uint32_t numTokens(uint32_t downsample) const { return (gridH / downsample) * (gridW / downsample); }
};


namespace detail {

// Python's round(): halves go to the even neighbour.
inline uint32_t roundByFactor(uint32_t n, uint32_t factor)
{
    return uint32_t(std::nearbyint(double(n) / factor)) * factor;
}

// The size, a multiple of unit() per side, that puts the image's token count
// in [minImageTokens, maxImageTokens] at about its aspect ratio.
inline void smartResize(const ProcessorConfig& cfg, uint32_t h, uint32_t w, uint32_t& outH, uint32_t& outW)
{
    const uint32_t u = cfg.unit();
    const double minPixels = double(cfg.minImageTokens) * u * u;
    const double maxPixels = double(cfg.maxImageTokens) * u * u;

    outH = std::max(u, roundByFactor(h, u));
    outW = std::max(u, roundByFactor(w, u));

    if (double(outH) * outW > maxPixels)
    {
        const double beta = std::sqrt(double(h) * w / maxPixels);
        outH = std::max(u, uint32_t(std::floor(h / beta / u)) * u);
        outW = std::max(u, uint32_t(std::floor(w / beta / u)) * u);
    }
    else if (double(outH) * outW < minPixels)
    {
        const double beta = std::sqrt(minPixels / (double(h) * w));
        outH = uint32_t(std::ceil(h * beta / u)) * u;
        outW = uint32_t(std::ceil(w * beta / u)) * u;
    }
}

// HF floors each side at patchSize here, not unit(); kept as it is.
inline bool isTooLarge(const ProcessorConfig& cfg, uint32_t h, uint32_t w)
{
    const uint32_t u = cfg.unit();
    const double hBar = std::max(cfg.patchSize, roundByFactor(h, u));
    const double wBar = std::max(cfg.patchSize, roundByFactor(w, u));
    return hBar * wBar > double(cfg.maxImageTokens) * u * u * cfg.maxPixelsTolerance;
}

// The tile grid (cols x rows) whose aspect ratio is closest to the image's; on
// a tie, the larger grid once the image covers half its area. The candidates
// run in increasing tile count. HF orders grids of equal count as a Python set
// iterates; an exact tie between two of those, which needs an aspect ratio
// exactly between theirs, may pick the other one there.
inline void tileGrid(const ProcessorConfig& cfg, uint32_t h, uint32_t w, uint32_t& cols, uint32_t& rows)
{
    std::vector<std::pair<uint32_t, uint32_t>> ratios;
    for (uint32_t n = cfg.minTiles; n <= cfg.maxTiles; ++n)
        for (uint32_t c = 1; c <= n; ++c)
            for (uint32_t r = 1; r <= n; ++r)
                if (c * r >= cfg.minTiles && c * r <= cfg.maxTiles &&
                    std::find(ratios.begin(), ratios.end(), std::make_pair(c, r)) == ratios.end())
                    ratios.emplace_back(c, r);
    std::stable_sort(ratios.begin(), ratios.end(), [](const auto& a, const auto& b) {
        return a.first * a.second < b.first * b.second;
    });

    const double aspect = double(w) / h;
    const double area = double(w) * h;
    double bestDiff = INFINITY;
    cols = rows = 1;
    for (const auto& [c, r] : ratios)
    {
        const double diff = std::abs(aspect - double(c) / r);
        if (diff < bestDiff)
        {
            bestDiff = diff;
            cols = c, rows = r;
        }
        else if (diff == bestDiff && area > 0.5 * cfg.tileSize * cfg.tileSize * c * r)
        {
            cols = c, rows = r;
        }
    }
}

// An [h, w, 3] region of bytes, rows `stride` pixels apart, to [h/P, w/P, P*P*3]
// floats in [-1, 1], (ph, pw, c) per row.
inline ImageView toPatches(const uint8_t* rgb, size_t stride, uint32_t h, uint32_t w, uint32_t P, std::string marker)
{
    ImageView view{ h / P, w / P, std::vector<float>(size_t(h) * w * 3), std::move(marker) };
    float* o = view.patches.data();
    for (uint32_t gy = 0; gy < view.gridH; ++gy)
        for (uint32_t gx = 0; gx < view.gridW; ++gx)
            for (uint32_t ph = 0; ph < P; ++ph)
            {
                const uint8_t* s = rgb + (size_t(gy * P + ph) * stride + size_t(gx) * P) * 3;
                for (uint32_t k = 0; k < P * 3; ++k)
                    *o++ = (float(s[k]) - 127.5f) / 127.5f;
            }
    return view;
}

}   // namespace detail


/////////////////////////////////////////////////////////////////////////////////////////
// processImage - an RGB image to the views the vision tower takes, in prompt order
//
// Up to about maxImageTokens * maxPixelsTolerance tokens' worth of pixels, the
// image is one view, resized to a multiple of unit() per side at close to its
// own aspect ratio. Past that it is cut into tileSize tiles on the grid closest
// to its aspect ratio, row by row, followed by the whole image as a thumbnail
// the size of the one-view case.
//
// Each tile is marked with its own row and column, so a 2-row, 4-column grid is
// marked row_1_col_1 ... row_1_col_4, row_2_col_1 ... row_2_col_4 in reading
// order, as transformers 5 writes them. (transformers 4.57 swaps the grid's rows
// and columns here.)
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<ImageView> processImage(
    const std::vector<uint8_t>& rgb, uint32_t width, uint32_t height, const ProcessorConfig& cfg = {})
{
    const uint32_t P = cfg.patchSize;
    const bool splitting = cfg.doImageSplitting && !(cfg.minTiles == 1 && cfg.maxTiles == 1);

    uint32_t h, w;
    detail::smartResize(cfg, height, width, h, w);

    std::vector<ImageView> views;
    if (!(splitting && detail::isTooLarge(cfg, height, width)))
    {
        views.push_back(detail::toPatches(resizeImage(rgb, width, height, w, h, cfg.resample).data(), w, h, w, P, ""));
        return views;
    }

    uint32_t cols, rows;
    detail::tileGrid(cfg, height, width, cols, rows);

    const uint32_t T = cfg.tileSize, W = T * cols;
    const std::vector<uint8_t> grid = resizeImage(rgb, width, height, W, T * rows, cfg.resample);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c)
        {
            views.push_back(detail::toPatches(
                grid.data() + (size_t(r) * T * W + size_t(c) * T) * 3,
                W,
                T,
                T,
                P,
                "<|img_row_" + std::to_string(r + 1) + "_col_" + std::to_string(c + 1) + "|>"));
        }

    if (cfg.useThumbnail)
        views.push_back(detail::toPatches(
            resizeImage(rgb, width, height, w, h, cfg.resample).data(), w, h, w, P, "<|img_thumbnail|>"));
    return views;
}

// An image file's RGB bytes, HWC. An ImageProcessor given no step only
// decodes, so it hands the file's 0~255 values back.
inline std::vector<uint8_t> decodeImage(const std::string& path, uint32_t& width, uint32_t& height)
{
    vai::utils::ImageProcessor image(path);
    const std::vector<float>& pixels = image;
    width = image.geometry().sourceWidth;
    height = image.geometry().sourceHeight;
    return std::vector<uint8_t>(pixels.begin(), pixels.end());
}

// The same, from an image file.
inline std::vector<ImageView> processImage(const std::string& path, const ProcessorConfig& cfg = {})
{
    uint32_t width, height;
    const std::vector<uint8_t> rgb = decodeImage(path, width, height);
    return processImage(rgb, width, height, cfg);
}


/////////////////////////////////////////////////////////////////////////////////////////
// imagePrompt - the text an image stands for in the prompt
//
//   <|image_start|> marker0 <image>*n0 marker1 <image>*n1 ... <|image_end|>
//
// One <image> per image token of each view, as HF's processor expands it, so the
// prompt's ids carry a run of ModelConfig::imageTokenId where each view goes.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::string imagePrompt(const std::vector<ImageView>& views, uint32_t downsample)
{
    std::string text = "<|image_start|>";
    for (const ImageView& view : views)
    {
        text += view.marker;
        for (uint32_t i = 0; i < view.numTokens(downsample); ++i)
            text += "<image>";
    }
    return text + "<|image_end|>";
}


}   // namespace model::experimental::lfm2vl

#endif   // EXPERIMENTAL_LFM2VL_PROCESSING_H
