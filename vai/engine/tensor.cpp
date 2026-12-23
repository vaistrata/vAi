#include "tensor.h"
#include "neural-net.h"   // getVaiDevice(), getVaiPool()
#include "quantize.h"     // quantize(), storeScales(), storePackedQuants(), packedQuant()
#include <atomic>
#include <bit>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>


namespace vai {




// IEEE-754 binary16 (F16) <-> binary32 (F32) bit conversion helpers.
// Written without branches so the loops over them vectorize; each was verified
// against its branching form over every input.

// F16 -> F32. A subnormal is normalized by one float subtract rather than a shift
// loop: biasing by 113<<23 puts the value where subtracting that same constant
// leaves it correctly normalized.
static inline float halfToFloat(uint16_t h)
{
    constexpr uint32_t magic      = 113u << 23;
    constexpr uint32_t shiftedExp = 0x7C00u << 13;

    const uint32_t o0   = uint32_t(h & 0x7FFFu) << 13;
    const uint32_t exp  = shiftedExp & o0;
    const uint32_t base = o0 + ((127u - 15u) << 23);

    const uint32_t infNan = base + ((128u - 16u) << 23);
    const uint32_t sub    = std::bit_cast<uint32_t>(
        std::bit_cast<float>(base + (1u << 23)) - std::bit_cast<float>(magic));

    uint32_t o = base;
    o = (exp == shiftedExp) ? infNan : o;
    o = (exp == 0)          ? sub    : o;
    return std::bit_cast<float>(o | (uint32_t(h & 0x8000u) << 16));
}


// F32 -> F16, round-to-nearest-even, NaN/Inf preserved.
// Written without branches so the loop over it can vectorize: every case is
// computed and then selected. Verified against the branching form over all 2^32
// inputs.
static inline uint16_t floatToHalf(float f)
{
    const uint32_t b      = std::bit_cast<uint32_t>(f);
    const uint32_t sign   = (b >> 16) & 0x8000u;
    const uint32_t expRaw = (b >> 23) & 0xFFu;
    const uint32_t mant   = b & 0x7FFFFFu;

    // Normal case with round-to-nearest-even folded in. A rounding carry lands in
    // bit 10 of mant10, and adding that to exp*1024 carries into the exponent on
    // its own, so a mantissa that overflowed needs no test of its own.
    const int32_t  exp    = int32_t(expRaw) - 112;                 // 127 - 15
    const uint32_t rest   = mant & 0x1FFFu;
    uint32_t mant10       = mant >> 13;
    mant10 += (rest > 0x1000u) | ((rest == 0x1000u) & (mant10 & 1u));
    const uint32_t normal = uint32_t(exp) * 0x400u + mant10;

    const uint32_t nanInf = 0x7C00u | (mant != 0 ? 0x0200u : 0u);

    uint32_t out = normal;
    out = (normal >= 0x7C00u) ? 0x7C00u : out;   // overflow saturates to inf
    out = (exp <= 0)          ? 0u      : out;   // underflow flushes to zero
    out = (expRaw == 0xFFu)   ? nanInf  : out;   // NaN / Inf pass through
    return uint16_t(sign | out);
}


// BF16 -> F32 bit conversion helper
static inline float bfloatToFloat(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}

// F32 -> BF16, round-to-nearest-even
static inline uint16_t floatToBfloat(float f)
{
    uint32_t b = std::bit_cast<uint32_t>(f);
    if (((b >> 23) & 0xFFu) == 0xFFu && (b & 0x7FFFFFu))     // NaN
        return uint16_t((b >> 16) | 0x40u);                  // canonical quiet NaN
    uint32_t rnd = b + 0x7FFFu + ((b >> 16) & 1u);
    return uint16_t(rnd >> 16);
}


// F16 -> BF16, round-to-nearest-even. F16 widens to F32 exactly, so the rounding
// is done there. The NaN case is not delegated to floatToBfloat: this one
// canonicalizes every NaN to 0x7FC0 where that one keeps the payload.
static inline uint16_t halfToBfloat(uint16_t h)
{
    const uint32_t f    = std::bit_cast<uint32_t>(halfToFloat(h));
    const uint32_t rnd  = (f + 0x7FFFu + ((f >> 16) & 1u)) >> 16;
    const uint32_t sign = h & 0x8000u;
    const uint32_t mag  = h & 0x7FFFu;

    uint32_t out = rnd;
    out = (mag == 0x7C00u) ? (sign | 0x7F80u) : out;         // inf
    out = (mag >  0x7C00u) ? (sign | 0x7FC0u) : out;         // NaN, canonicalized
    return uint16_t(out);
}


// BF16 -> F16, NaN/Inf preserved, overflow -> inf, underflow -> 0.
// BF16 is the top half of an F32, so widening costs a shift and the narrowing
// rules are floatToHalf's already.
static inline uint16_t bfloatToHalf(uint16_t b)
{
    return floatToHalf(bfloatToFloat(b));
}


// A load-time pass touches every element of a tensor, and a checkpoint holds
// billions of them. Splitting [0, count) across cores pays once a tensor is large
// enough that starting the threads disappears next to the work they do.
template <typename Fn>
static void parallelChunks(size_t count, Fn fn, size_t minPerThread = size_t(1) << 20)
{
    const unsigned cores = std::thread::hardware_concurrency();
    const size_t threads = std::min<size_t>(cores ? cores : 1, count / minPerThread);

    if (threads <= 1)
    {
        fn(size_t(0), count);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(threads - 1);

    const size_t chunk = count / threads;
    for (size_t t = 1; t < threads; ++t)
    {
        const size_t begin = t * chunk;
        const size_t end   = (t + 1 == threads) ? count : begin + chunk;
        workers.emplace_back([=] { fn(begin, end); });
    }
    fn(size_t(0), chunk);   // this thread takes the first chunk

    for (std::thread& worker : workers)
        worker.join();
}

template <typename Src, typename Dst, typename Fn>
static void transformParallel(const Src* src, Dst* dst, size_t count, Fn fn)
{
    parallelChunks(count, [=](size_t begin, size_t end) {
        std::transform(src + begin, src + end, dst + begin, fn);
    });
}


// 32 x 32 tiles keep both a tile's source rows and its destination rows in cache;
// the bands of 32 source rows split across cores, about 1M elements a thread or more.
template <typename T>
static void transposeTiled(const T* src, T* dst, size_t rows, size_t cols)
{
    constexpr size_t kTile = 32;
    const size_t bands = (rows + kTile - 1) / kTile;
    const size_t minBands = std::max<size_t>(1, (size_t(1) << 20) / (kTile * std::max<size_t>(cols, 1)));

    auto transposeBands = [=](size_t begin, size_t end) {
        for (size_t r0 = begin * kTile; r0 < std::min(rows, end * kTile); r0 += kTile)
        {
            const size_t r1 = std::min(rows, r0 + kTile);
            for (size_t c0 = 0; c0 < cols; c0 += kTile)
            {
                const size_t c1 = std::min(cols, c0 + kTile);
                for (size_t r = r0; r < r1; ++r)
                    for (size_t c = c0; c < c1; ++c)
                        dst[c * rows + r] = src[r * cols + c];
            }
        }
    };
    parallelChunks(bands, transposeBands, minBands);
}

void transpose2d(const void* src, void* dst, size_t rows, size_t cols, size_t elemSize)
{
    if (elemSize == 2)
        transposeTiled(static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), rows, cols);
    else if (elemSize == 4)
        transposeTiled(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), rows, cols);
    else
        VAI_ASSERT(false && "transpose2d: 2- or 4-byte elements only");
}


// Quantizes `count` fp32 (float) or fp16 (uint16_t) values, the cores splitting them between scales.
// fp16 is widened a piece at a time, so the piece stays in cache.
template <typename T>
static void quantizeFloats(const T* src, void* dst, Dtype dstDtype, size_t count)
{
    const size_t per = size_t(perScale(dstDtype));
    VAI_ASSERT(count % per == 0);

    std::atomic<bool> finite{ true };
    auto quantizeChunk = [&](size_t begin, size_t end) {
        const size_t first = begin * per, last = end * per;
        if constexpr (std::is_same_v<T, float>)
        {
            if (!quantize(dstDtype, src + first, last - first, dst, count, first))
                finite = false;
        }
        else
        {
            const size_t piece = std::max<size_t>(8192 / per, 1) * per;   // whole scales, about 8192 values
            std::vector<float> wide(piece);
            for (size_t e = first; e < last; e += piece)
            {
                const size_t m = std::min(piece, last - e);
                std::transform(src + e, src + e + m, wide.data(), halfToFloat);
                if (!quantize(dstDtype, wide.data(), m, dst, count, e))
                    finite = false;
            }
        }
    };
    parallelChunks(count / per, quantizeChunk, std::max<size_t>((size_t(1) << 20) / per, 1));

    if (!finite)
        throw std::runtime_error("convertDtype: a value to quantize is not finite");
}


// dtype-tagged element-wise conversion of `count` elements from src to dst.
// Handles all fp32 / fp16 combinations and fp32 / fp16 to a quantized dtype; same-dtype is a memcpy.
void convertDtype(const void* src, Dtype srcDtype,
                  void* dst, Dtype dstDtype, size_t count)
{
    if (srcDtype == dstDtype)
    {
        std::memcpy(dst, src, tensorBytes(srcDtype, count));
        return;
    }

    if (isQuantDtype(dstDtype))
    {
        VAI_ASSERT(srcDtype == Dtype::Fp32 || srcDtype == Dtype::Fp16);
        if (srcDtype == Dtype::Fp32)
            quantizeFloats(static_cast<const float*>(src), dst, dstDtype, count);
        else
            quantizeFloats(static_cast<const uint16_t*>(src), dst, dstDtype, count);
        return;
    }

    auto sF = static_cast<const float*>(src);
    auto sU = static_cast<const uint16_t*>(src);
    auto dF = static_cast<float*>(dst);
    auto dU = static_cast<uint16_t*>(dst);

    VAI_ASSERT(!isQuantDtype(srcDtype) && "convertDtype: a quantized dtype does not convert back");
    constexpr auto K = [](Dtype s, Dtype d) { return (unsigned(s) << 2) | unsigned(d); };
    using D = Dtype;
    switch (K(srcDtype, dstDtype))
    {
        case K(D::Fp32, D::Fp16): transformParallel(sF, dU, count, floatToHalf);   break;
        case K(D::Fp16, D::Fp32): transformParallel(sU, dF, count, halfToFloat);   break;
    }
}


// Converts count elements stored as storedType (a file dtype, BF16 included) into
// dstDtype on the calling thread. BF16 is a file format only, not a tensor dtype:
// it widens losslessly to fp32 unless fp16 is asked for.
static void convertStored(const char* src, const std::string& storedType, char* dst, Dtype dstDtype, size_t count)
{
    const Dtype srcDtype = (storedType == "BF16") ? Dtype::None : dtypeFromString(storedType);
    auto sU = reinterpret_cast<const uint16_t*>(src);
    auto sF = reinterpret_cast<const float*>(src);
    auto dU = reinterpret_cast<uint16_t*>(dst);
    auto dF = reinterpret_cast<float*>(dst);
    if (srcDtype == dstDtype)                                   std::memcpy(dst, src, count * bytesPerElement(dstDtype));
    else if (srcDtype == Dtype::None && dstDtype == Dtype::Fp32) std::transform(sU, sU + count, dF, bfloatToFloat);
    else if (srcDtype == Dtype::None)                           std::transform(sU, sU + count, dU, bfloatToHalf);
    else if (dstDtype == Dtype::Fp16)                           std::transform(sF, sF + count, dU, floatToHalf);
    else                                                        std::transform(sU, sU + count, dF, halfToFloat);
}


// Stored quantized: quants [N, K] of 8 or 4 bits under float scales.
Dtype dtypeFromRef(const SafetensorRef& ref)
{
    const std::optional<QuantParams> params = ref.getQuantParams();
    if (!params)
        return dtypeFromString(ref.getDataType());

    const std::vector<uint32_t> shape = ref.getShape();
    if (shape.size() != 2)
        throw std::runtime_error(ref.key + ": stored quantized, but not as [N, K]");

    const int per = params->perScale();
    if (per == 0)
        throw std::runtime_error(ref.key + ": its scales do not fit it");

    const Dtype name = params->bits == 8 ? Dtype::Qint8 : Dtype::Qint4;
    const Dtype dtype = makeQuantDtype(name, { .perScale = per, .offset = bool(params->zeroPoints) });
    if ((params->bits != 8 && params->bits != 4) || !quantizable(dtype, shape))
        throw std::runtime_error(ref.key + ": no dtype holds it as it is stored");
    return dtype;
}


// Worker threads take the parts of srcBytes in turn: part(buf, pos, n) reads the n bytes at pos and
// places them, so the drive keeps several reads in flight and a part is placed while other parts are
// being read. buf is the worker's staging buffer, sized for a part when `staged`. The staging buffers
// belong to the calling thread and are reused across loads, so their pages fault in once.
template <typename Part>
static void readParts(size_t srcBytes, bool staged, Part part)
{
    constexpr size_t kPartBytes = size_t(8) << 20;
    constexpr unsigned kWorkers = 8;

    const size_t parts = (srcBytes + kPartBytes - 1) / kPartBytes;
    const unsigned workers = unsigned(std::min<size_t>(kWorkers, parts));

    thread_local HostBuffer staging[kWorkers];
    char* buf[kWorkers];
    for (unsigned w = 0; w < workers; ++w)
    {
        if (staged && staging[w].size() < kPartBytes)
            staging[w].resize(kPartBytes);
        buf[w] = staging[w].data();
    }

    std::atomic<size_t> next{ 0 };
    auto work = [&](unsigned w)
    {
        for (size_t i; (i = next++) < parts;)
        {
            const size_t pos = i * kPartBytes;
            part(buf[w], pos, std::min(kPartBytes, srcBytes - pos));
        }
    };

    std::vector<std::thread> threads;
    for (unsigned w = 1; w < workers; ++w)
        threads.emplace_back(work, w);
    work(0);
    for (std::thread& t : threads)
        t.join();
}


// Reads srcBytes of ref, a float tensor, from byteOffset into dst as dstDtype. A part that is not
// stored as dstDtype is converted by the worker that read it.
static void loadInto(
    const SafetensorRef& ref, size_t byteOffset, size_t srcBytes, const std::string& storedType, char* dst,
    Dtype dstDtype)
{
    if (!ref.storedFloat())
        throw std::runtime_error(ref.key + ": an integer tensor without scales");
    VAI_ASSERT(!isQuantDtype(dstDtype));   // a load does not quantize

    const bool same = storedType != "BF16" && dtypeFromString(storedType) == dstDtype;
    const size_t srcElem = ref.bytesPerStored(), dstElem = bytesPerElement(dstDtype);
    readParts(srcBytes, !same, [&](char* buf, size_t pos, size_t n) {
        if (same)
            ref.readInto(dst + pos, byteOffset + pos, n);
        else
        {
            ref.readInto(buf, byteOffset + pos, n);
            convertStored(buf, storedType, dst + pos / srcElem * dstElem, dstDtype, n / srcElem);
        }
    });
}


// The scales of a weight stored quantized, into a buffer of `dtype` laid out for `total` elements,
// the weight's from `first`.
static void loadScales(const SafetensorRef& ref, char* dst, Dtype dtype, size_t total, size_t first)
{
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): called only for a weight stored quantized
    const QuantParams params = *ref.getQuantParams();
    const std::vector<uint32_t> shape = ref.getShape();
    const size_t N = shape[0], K = shape[1];
    VAI_ASSERT(dtype == dtypeFromRef(ref));

    // The scales the file holds, as fp32.
    const std::string scaleType = params.scales.getDataType();
    HostBuffer bytes(params.scales.byteSize());
    params.scales.readInto(bytes.data());

    std::vector<float> scales(bytes.size() / params.scales.bytesPerStored()), offsets;
    convertStored(bytes.data(), scaleType, reinterpret_cast<char*>(scales.data()), Dtype::Fp32, scales.size());
    const bool oneScale = scales.size() == 1;   // one in the file for it all

    // A scale's zero point becomes its offset: scale * (quant - zero) is scale * quant - scale * zero.
    if (params.zeroPoints)
    {
        HostBuffer zeros(params.zeroPoints->byteSize());
        params.zeroPoints->readInto(zeros.data());

        const size_t perStored = ref.elementsPerStored(), G = oneScale ? 1 : scales.size() / N;
        offsets.resize(scales.size());
        for (size_t i = 0; i < scales.size(); ++i)
        {
            const int zero = perStored == 1 ? int8_t(zeros.data()[i]) : packedQuant(zeros.data(), params.bits, G, i);
            offsets[i] = scales[i] * float(-zero);
        }
    }

    // One scale for it all goes to every row.
    if (oneScale)
    {
        const size_t count = scaleCount(dtype, N * K);
        const float scale = scales[0], offset = offsets.empty() ? 0.0f : offsets[0];
        scales.assign(count, scale);
        if (!offsets.empty())
            offsets.assign(count, offset);
    }

    if (!storeScales(
            dtype, scales.data(), offsets.empty() ? nullptr : offsets.data(), scales.size(), dst, total, first))
        throw std::runtime_error(ref.key + ": a scale is not finite");
}


// Reads a weight stored quantized into a buffer of `dtype` laid out for `total` elements, the weight's
// from `first`: its quants, which the file holds an int8 each or packed in 32-bit words, then its scales.
static void loadQuantizedInto(const SafetensorRef& ref, char* dst, Dtype dtype, size_t total, size_t first)
{
    const size_t srcElem = ref.bytesPerStored(), perStored = ref.elementsPerStored();
    const bool packed = perStored > 1;
    readParts(ref.byteSize(), packed, [&](char* buf, size_t pos, size_t n) {
        if (!packed)   // an int8 is a quant as the buffer holds it
            ref.readInto(dst + quantBytes(dtype, first) + pos, pos, n);
        else
        {
            ref.readInto(buf, pos, n);
            storePackedQuants(dtype, buf, n / srcElem * perStored, dst, first + pos / srcElem * perStored);
        }
    });

    loadScales(ref, dst, dtype, total, first);
}


Tensor::Tensor(const SafetensorRef& ref, Dtype targetDtype)
: data_(std::make_shared<TensorData>(targetDtype == Dtype::None ? dtypeFromRef(ref) : targetDtype))
{
    shape_ = ref.getShape();
    if (ref.storedQuantized() && dtype() != dtypeFromRef(ref))
        throw std::runtime_error(ref.key + ": stored quantized, loads only as its dtypeFromRef()");

    const std::string storedType = ref.getDataType();
    const size_t count    = numElements();
    const size_t srcBytes = ref.byteSize();
    const size_t dstBytes = tensorBytes(dtype(), count);

    data_->hostData_.resize(dstBytes);
    if (ref.storedQuantized())
        loadQuantizedInto(ref, data_->hostData_.data(), dtype(), count, 0);
    else
        loadInto(ref, 0, srcBytes, storedType, data_->hostData_.data(), dtype());
}


// Checkpoint tensors stacked along the leading axis, the inverse of split().
// Each is read into its own part of one buffer, so the bytes are written once.
Tensor concat(std::initializer_list<SafetensorRef> refs, Dtype targetDtype)
{
    return concat(std::vector<SafetensorRef>(refs), targetDtype);
}

Tensor concat(const std::vector<SafetensorRef>& refs, Dtype targetDtype)
{
    VAI_ASSERT(refs.size() > 0);
    VAI_ASSERT(targetDtype != Dtype::None);

    const SafetensorRef& head = refs.front();
    const std::string storedType = head.getDataType();

    std::vector<uint32_t> shape = head.getShape();
    VAI_ASSERT(!shape.empty());
    shape[0] = 0;

    // Sizes are kept from this pass: byteSize() costs a map lookup and a shape
    // product, and the read below would otherwise ask for them a second time.
    std::vector<size_t> sizes;
    sizes.reserve(refs.size());

    for (const SafetensorRef& ref : refs)
    {
        if (ref.getDataType() != storedType)
            throw std::runtime_error(head.key + " and " + ref.key + " are not stored alike");
        if (ref.storedQuantized() && targetDtype != dtypeFromRef(ref))
            throw std::runtime_error(ref.key + ": stored quantized, loads only as its dtypeFromRef()");

        const std::vector<uint32_t> part = ref.getShape();
        VAI_ASSERT(part.size() == shape.size());
        for (size_t d = 1; d < part.size(); ++d)   // only the leading axis adds up
            VAI_ASSERT(part[d] == shape[d]);

        shape[0] += part[0];
        sizes.push_back(ref.byteSize());
    }

    Tensor out(shape, targetDtype);
    HostBuffer& host = out.data_->hostData_;
    host.resize(out.numBytes());

    // Each part lands at its own offset of the one buffer.
    const size_t srcElem = head.bytesPerStored();
    const size_t total = out.numElements();
    size_t first = 0;
    size_t i = 0;
    for (const SafetensorRef& ref : refs)
    {
        if (ref.storedQuantized())
            loadQuantizedInto(ref, host.data(), targetDtype, total, first);
        else
            loadInto(ref, 0, sizes[i], storedType, host.data() + first * bytesPerElement(targetDtype), targetDtype);
        first += sizes[i++] / srcElem * ref.elementsPerStored();
    }

    return out;
}



Tensor slice(const SafetensorRef& ref, uint32_t begin, uint32_t end, Dtype targetDtype)
{
    VAI_ASSERT(targetDtype != Dtype::None);
    if (ref.storedQuantized())
        throw std::runtime_error(ref.key + ": slice() of a weight stored quantized is not supported");

    std::vector<uint32_t> shape = ref.getShape();
    VAI_ASSERT(!shape.empty());
    VAI_ASSERT(begin < end && end <= shape[0]);

    const std::string storedType = ref.getDataType();
    const size_t rowBytes  = ref.byteSize() / shape[0];   // as stored
    const size_t srcOffset = size_t(begin) * rowBytes;
    const size_t srcBytes  = size_t(end - begin) * rowBytes;

    shape[0] = end - begin;

    Tensor out(shape, targetDtype);
    HostBuffer& host = out.data_->hostData_;
    host.resize(out.numBytes());
    loadInto(ref, srcOffset, srcBytes, storedType, host.data(), targetDtype);

    return out;
}


Tensor sum(const SafetensorRef& a, const SafetensorRef& b, Dtype targetDtype)
{
    VAI_ASSERT(targetDtype != Dtype::None && !isQuantDtype(targetDtype));

    Tensor ta(a, Dtype::Fp32);
    Tensor tb(b, Dtype::Fp32);

    // Axes align from the back; each pair is equal or has a 1.
    const size_t rank = std::max(ta.shape().size(), tb.shape().size());
    std::vector<uint32_t> da(rank, 1), db(rank, 1), shape(rank);
    std::copy(ta.shape().begin(), ta.shape().end(), da.end() - ta.shape().size());
    std::copy(tb.shape().begin(), tb.shape().end(), db.end() - tb.shape().size());
    size_t count = 1;
    for (size_t d = 0; d < rank; ++d)
    {
        VAI_ASSERT(da[d] == db[d] || da[d] == 1 || db[d] == 1);
        shape[d] = std::max(da[d], db[d]);
        count *= shape[d];
    }

    // Leading 1s, then exactly the result's trailing axes: a flat index modulo
    // its size reaches the element.
    auto isSuffix = [&](const std::vector<uint32_t>& dims)
    {
        size_t d = 0;
        while (d < rank && dims[d] == 1) ++d;
        return std::equal(dims.begin() + d, dims.end(), shape.begin() + d);
    };

    float* pa = reinterpret_cast<float*>(ta.data_->hostData_.data());
    const float* pb = static_cast<const float*>(tb.hostData());
    const size_t countA = ta.numElements(), countB = tb.numElements();

    // When a has the result's shape, b is added where a was read.
    std::vector<float> fresh(da == shape ? 0 : count);
    float* out = fresh.empty() ? pa : fresh.data();

    if (isSuffix(da) && isSuffix(db))
    {
        parallelChunks(count, [=](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i)
                out[i] = pa[countA == count ? i : i % countA] + pb[i % countB];
        });
    }
    else
    {
        // A broadcast axis takes stride 0.
        std::vector<size_t> strideA(rank), strideB(rank);
        for (size_t d = rank, sA = 1, sB = 1; d-- > 0; sA *= da[d], sB *= db[d])
        {
            strideA[d] = (da[d] == 1) ? 0 : sA;
            strideB[d] = (db[d] == 1) ? 0 : sB;
        }
        parallelChunks(count, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i)
            {
                size_t rest = i, ia = 0, ib = 0;
                for (size_t d = rank; d-- > 0; rest /= shape[d])
                {
                    const size_t c = rest % shape[d];
                    ia += c * strideA[d];
                    ib += c * strideB[d];
                }
                out[i] = pa[ia] + pb[ib];
            }
        });
    }

    if (out == pa && targetDtype == Dtype::Fp32)
        return ta.reshape(shape);

    Tensor result(shape, targetDtype);
    result.data_->hostData_.resize(result.numBytes());
    convertDtype(out, Dtype::Fp32, result.data_->hostData_.data(), targetDtype, count);
    return result;
}


Tensor convert(const Tensor& src, Dtype dtype)
{
    VAI_ASSERT(src.hasHostData());   // an uploaded tensor's host data is gone
    if (isQuantDtype(src.dtype()))
        return src;
    VAI_ASSERT(src.baseOffset_ == 0 && src.scaleOffset_ == 0);
    if (!quantizable(dtype, src.shape_))
        dtype = Dtype::Fp16;   // what a quantized dtype cannot hold
    if (src.dtype() == dtype)
        return src;

    Tensor out(src.shape_, dtype);
    out.data_->hostData_.resize(out.numBytes());
    convertDtype(src.hostData(), src.dtype(), out.data_->hostData_.data(), dtype, src.numElements());
    return out;
}


Tensor& Tensor::setFloats(const std::vector<float>& inData)
{
    VAI_ASSERT(numElements() == inData.size());
    return setFloats(inData.data());
}


Tensor& Tensor::setFloats(std::vector<float>&& inData)
{
    const std::vector<float> consumed = std::move(inData);   // the caller's buffer is freed on return
    return setFloats(consumed);
}


Tensor& Tensor::setFloats(const float* inData)
{
    VAI_ASSERT(validShape() && baseOffset_ == 0 && scaleOffset_ == 0);
    VAI_ASSERT(quantizable(data_->dtype_, shape_));
    const size_t count = numElements();

    data_->lastSubmission_ = {nullptr, 0};
    data_->hostUploaded_ = false;

    data_->hostData_.resize(numBytes());
    convertDtype(inData, Dtype::Fp32, data_->hostData_.data(), data_->dtype_, count);
    return *this;
}


std::shared_ptr<BufferPool> Tensor::pool()
{
    static std::shared_ptr<BufferPool> p =
        std::make_shared<BufferPool>(BufferPoolConfig{getVaiDevice(), 0});
    return p;
}

static eva::CommandBuffer& downloadCmd()
{
    static eva::CommandBuffer cmd = getVaiDevice().newCommandBuffer(
        eva::queue_compute, eva::COMMAND_POOL_CREATE::RESET_COMMAND_BUFFER);
    return cmd;
}

Tensor& Tensor::downloadToHost()
{
    VAI_ASSERT(data_ && data_->buffer_);
    VAI_ASSERT(data_->lastSubmission_.second && "downloadToHost(): tensor is not a forward output");
    VAI_ASSERT(scaleOffset_ == 0);

    if (data_->hostSyncedAt_ != data_->lastSubmission_)
    {
        const size_t bytes = numBytes();
        const size_t cap = nextPow2(bytes);

        // transient readback (exact alloc, reuse up to pow2)
        PooledBuffer readback = pool()->requestBuffer(
            eva::BUFFER_USAGE::TRANSFER_DST,
            eva::MEMORY_PROPERTY::HOST_CACHED | eva::MEMORY_PROPERTY::HOST_VISIBLE,
            bytes, cap);

        downloadCmd().begin(eva::COMMAND_BUFFER_USAGE::ONE_TIME_SUBMIT)
            .copyBuffer(data_->buffer_.buffer, readback.buffer, byteOffset(), 0, bytes)
        .end().submit().wait();

        data_->hostData_.resize(bytes);

        // HOST_CACHED: invalidate (after map) so the device write is visible to the CPU
        uint8_t* src = readback.buffer.map();
        readback.buffer.invalidate();
        std::memcpy(data_->hostData_.data(), src, bytes);

        data_->hostSyncedAt_ = data_->lastSubmission_;
    }
    return *this;
}


} // namespace vai
