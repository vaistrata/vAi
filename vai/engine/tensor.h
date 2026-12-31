#ifndef VAI_ENGINE_TENSOR_H
#define VAI_ENGINE_TENSOR_H


#include "error.h"
#include "safetensors-parser.h"
#include "buffer-pool.h"
#include "quantize.h"
#include <array>
#include <initializer_list>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>
#include <cstring>
#include <utility>

namespace vai {

class NeuralNet;

// A quantized dtype is the value [elemPerScale][offset][bits].
enum class Dtype { Fp32, Fp16, None, Qint8 = 3208, Qint4 = 3204 };

constexpr bool isQuantDtype(Dtype dt) noexcept
{
    return dt != Dtype::Fp32 && dt != Dtype::Fp16 && dt != Dtype::None;
}

constexpr size_t bytesPerElement(Dtype dt) noexcept
{
    switch (dt)
    {
    case Dtype::Fp16:
        return 2;
    case Dtype::Fp32:
        return 4;
    case Dtype::None:
    case Dtype::Qint8:
    case Dtype::Qint4:
        return 0;
    }
    return 0;   // a quantized dtype has no element size: use tensorBytes()
}

// The bits a quant of dtype `dt` takes: 0 for a float dtype.
constexpr uint32_t quantBits(Dtype dt) noexcept
{
    return isQuantDtype(dt) ? uint32_t(dt) % 10 : 0;
}

// The quantized dtype of `name`'s bits with a scale every `elemPerScale` elements, and an offset or not.
inline Dtype qDtype(Dtype name, uint32_t elemPerScale, bool offset = false)
{
    VAI_ASSERT(isQuantDtype(name));
    VAI_ASSERT(elemPerScale != 0 && elemPerScale % 8 == 0 && elemPerScale <= uint32_t(INT32_MAX) / 100);
    return Dtype((elemPerScale * 10 + uint32_t(offset)) * 10 + quantBits(name));
}

// The scheme of a quantized dtype's scales, read from its value.
constexpr QuantScheme quantScheme(Dtype dt) noexcept
{
    return { uint32_t(dt) / 100, uint32_t(dt) / 10 % 10 != 0, uint32_t(dt) % 10 };
}

inline size_t tensorBytes(Dtype dt, size_t count) noexcept
{
    return isQuantDtype(dt)
               ? quantScheme(dt).quantBytes(count) + quantScheme(dt).scaleBytes(count)
               : count * bytesPerElement(dt);
}

// Tensor dtype a safetensors dtype string loads as. BF16 is a file format
// only, not a tensor dtype - it loads as fp32 (lossless) unless the caller
// requests a target dtype (see Tensor(SafetensorRef, Dtype)).
inline Dtype dtypeFromString(const std::string& s)
{
    if (s == "F32")  return Dtype::Fp32;
    if (s == "F16")  return Dtype::Fp16;
    if (s == "BF16") return Dtype::Fp32;
    VAI_ASSERT(false && "Unsupported dtype string");
    return Dtype::Fp32;
}


// Element-wise dtype conversion of `count` elements (host-side).
// Handles all fp32 / fp16 combinations and fp32 / fp16 to a quantized dtype; same-dtype is a memcpy.
void convertDtype(const void* src, Dtype srcDtype, void* dst, Dtype dstDtype, size_t count);

// [rows, cols] of 2- or 4-byte elements to [cols, rows] (host-side), in cache
// tiles split across cores.
void transpose2d(const void* src, void* dst, size_t rows, size_t cols, size_t elemSize);


class Tensor;

// Checkpoint tensors stacked along the leading axis, the inverse of split().
// Each is read into its own part of one buffer, so the bytes are written once.
// Every ref must share a dtype and its trailing dimensions.
Tensor concat(const std::vector<SafetensorRef>& refs, Dtype targetDtype);
Tensor concat(std::initializer_list<SafetensorRef> refs, Dtype targetDtype);


// Rows [begin, end) of a checkpoint tensor's leading axis. Only those bytes
// leave the file, so the rows left out cost neither a read nor a conversion.
Tensor slice(const SafetensorRef& ref, uint32_t begin, uint32_t end, Dtype targetDtype);


// a + b under numpy broadcasting (e.g. a position table [N, D] plus a bias
// [D]). Summed in fp32 and rounded to targetDtype once.
Tensor sum(const SafetensorRef& a, const SafetensorRef& b, Dtype targetDtype);


// A float tensor's host data converted to dtype, in a new tensor; src itself when it is already dtype.
// A shape a quantized dtype cannot hold converts to Fp16 instead, as Tensor(SafetensorRef, Dtype) loads it.
Tensor convert(const Tensor& src, Dtype dtype);


// Smallest power of two >= n (with nextPow2(0) == 1). Used to bucket grow-only
// buffer capacities so they grow only occasionally and reuse across shapes.
inline size_t nextPow2(size_t n) noexcept
{
    if (n <= 1) return 1;
    n--;
    for (size_t shift = 1; shift < sizeof(size_t) * 8; shift <<= 1)
        n |= n >> shift;
    return n + 1;
}


// A tensor's host bytes: its own allocation, a vector taken from the caller, or the caller's memory.
class HostBuffer
{
    std::shared_ptr<char[]> bytes_;
    size_t size_ = 0;
    size_t capacity_ = 0;

public:
    HostBuffer() = default;
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    // Neither keeps the old bytes nor zeroes the new ones: the caller writes them all.
    void allocate(size_t size)
    {
        if (size > capacity_)
        {
            bytes_.reset(new char[size]);
            capacity_ = size;
        }
        size_ = size;
    }

    template <typename T>
    void take(std::vector<T>&& values)
    {
        auto owner = std::make_shared<std::vector<T>>(std::move(values));
        bytes_ = std::shared_ptr<char[]>(owner, reinterpret_cast<char*>(owner->data()));
        size_ = capacity_ = owner->size() * sizeof(T);
    }

    // The bytes stay the caller's. Capacity 0 makes the next allocate() leave them alone.
    void borrow(const void* bytes, size_t size)
    {
        bytes_ = std::shared_ptr<char[]>(std::shared_ptr<void>(), static_cast<char*>(const_cast<void*>(bytes)));
        size_ = size;
        capacity_ = 0;
    }

    void release()
    {
        bytes_.reset();
        size_ = capacity_ = 0;
    }

    char* data() { return bytes_.get(); }
    const char* data() const { return bytes_.get(); }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
};


// The host types the setters and getters of a Tensor take. uint16_t holds fp16 bits.
template <typename T>
inline constexpr bool isHostType =
    std::is_same_v<T, float> || std::is_same_v<T, uint16_t> || std::is_same_v<T, int32_t> ||
    std::is_same_v<T, uint32_t>;


class TensorData
{
    friend class Tensor;
    friend class NeuralNet;
    friend Tensor concat(const std::vector<SafetensorRef>& refs, Dtype targetDtype);
    friend Tensor slice(const SafetensorRef& ref, uint32_t begin, uint32_t end, Dtype targetDtype);
    friend Tensor sum(const SafetensorRef& a, const SafetensorRef& b, Dtype targetDtype);
    friend Tensor convert(const Tensor& src, Dtype dtype);

    HostBuffer hostData_;
    bool hostUploaded_ = false;     // hostData_ is already on the device; a setter clears it

    const Dtype dtype_;
    vai::PooledBuffer buffer_;

    std::pair<NeuralNet*, uint64_t> lastSubmission_{nullptr, 0};
    std::pair<NeuralNet*, uint64_t> hostSyncedAt_{nullptr, 0};

public:
    TensorData(Dtype dt = Dtype::Fp32) : dtype_(dt)
    {
        VAI_ASSERT(dt != Dtype::None);
    }
    ~TensorData()
    {
        buffer_.release();
    }
};


class Tensor
{
    friend class NeuralNet;
    friend Tensor concat(const std::vector<SafetensorRef>& refs, Dtype targetDtype);
    friend Tensor slice(const SafetensorRef& ref, uint32_t begin, uint32_t end, Dtype targetDtype);
    friend Tensor sum(const SafetensorRef& a, const SafetensorRef& b, Dtype targetDtype);
    friend Tensor convert(const Tensor& src, Dtype dtype);

    std::shared_ptr<TensorData> data_;
    std::vector<uint32_t> shape_;
    uint32_t baseOffset_ = 0;    // in elements, not bytes; != 0 means this is a slice()
    uint32_t scaleOffset_ = 0;   // quantized: bytes its scales start past its quants; != 0 means part of a tensor

    void markHostUploaded() { VAI_ASSERT(data_); data_->hostUploaded_ = true; }

    void clearHostData()
    {
        VAI_ASSERT(data_);
        data_->hostData_.release();
    }

    // What every setter does first: the values to come are neither uploaded nor a forward output.
    void beginHostWrite()
    {
        VAI_ASSERT(validShape() && baseOffset_ == 0 && scaleOffset_ == 0);
        VAI_ASSERT(!isQuantDtype(dtype()) || quantScheme(dtype()).fits(shape_));
        data_->lastSubmission_ = { nullptr, 0 };
        data_->hostUploaded_ = false;
    }

    // Copies or converts numElements() values.
    template <typename T>
    Tensor& setData(const T* src)
    {
        static_assert(isHostType<T>, "setData: the values are float, uint16_t (fp16 bits), int32_t or uint32_t");
        beginHostWrite();
        data_->hostData_.allocate(numBytes());
        char* dst = data_->hostData_.data();

        if constexpr (std::is_same_v<T, float>)
            convertDtype(src, Dtype::Fp32, dst, dtype(), numElements());
        else if constexpr (std::is_same_v<T, uint16_t>)
            convertDtype(src, Dtype::Fp16, dst, dtype(), numElements());
        else
        {
            VAI_ASSERT(dtype() == Dtype::Fp32 && "setData: integers go into an Fp32 tensor");
            std::memcpy(dst, src, numBytes());
        }
        return *this;
    }

    // An Element is a T or an array of T's.
    template <typename T, typename Element>
    Tensor& takeVector(std::vector<Element>&& src)
    {
        VAI_ASSERT(numElements() * sizeof(T) == src.size() * sizeof(Element));
        if (sizeof(T) != bytesPerElement(dtype()))
        {
            const std::vector<Element> consumed = std::move(src);   // the caller's buffer is freed on return
            return setData(reinterpret_cast<const T*>(consumed.data()));
        }

        beginHostWrite();
        data_->hostData_.take(std::move(src));
        return *this;
    }

public:
    Tensor(const std::vector<uint32_t>& shape, Dtype dtype = Dtype::Fp32)
    : data_(std::make_shared<TensorData>(dtype)), shape_(shape) {}

    Tensor(const SafetensorRef& ref, Dtype targetDtype = Dtype::None);

    Tensor() = default;
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor& operator=(Tensor&&) = default;

    void bindBuffer(vai::PooledBuffer buf, uint32_t baseOffset = 0)
    {
        VAI_ASSERT(data_ && baseOffset_ == 0 && scaleOffset_ == 0);
        VAI_ASSERT(!isQuantDtype(dtype()) || baseOffset * quantBits(dtype()) % 32 == 0);
        data_->buffer_.release();
        data_->buffer_ = std::move(buf);
        baseOffset_ = baseOffset;
        VAI_ASSERT(!data_->buffer_ || byteOffset() + numBytes() <= data_->buffer_.buffer.size());
    }

    // Writes every element. The type of the values decides how: float and fp16 values convert to
    // this tensor's dtype, integers keep their bits in an Fp32 tensor.
    template <typename T>
    Tensor& setData(const std::vector<T>& src)
    {
        VAI_ASSERT(numElements() == src.size());
        return setData(src.data());
    }

    template <typename T>
    Tensor& setData(std::initializer_list<T> src)
    {
        VAI_ASSERT(numElements() == src.size());
        return setData(src.begin());
    }

    // Takes the vector over without a copy, unless its values convert.
    template <typename T>
    Tensor& setData(std::vector<T>&& src)
    {
        return takeVector<T>(std::move(src));
    }

    // The same for the rows of a [n, N] tensor.
    template <typename T, size_t N>
    Tensor& setData(std::vector<std::array<T, N>>&& src)
    {
        return takeVector<T>(std::move(src));
    }

    // Keeps only the pointer: the values must stay alive until another setter or this tensor's end.
    template <typename T>
    Tensor& setRawData(const T* src)
    {
        static_assert(isHostType<T>, "setRawData: the values are float, uint16_t (fp16 bits), int32_t or uint32_t");
        beginHostWrite();
        VAI_ASSERT(sizeof(T) == bytesPerElement(dtype()) && "setRawData<T>: sizeof(T) != element size");
        data_->hostData_.borrow(src, numBytes());
        return *this;
    }

    /**
     * The same data seen as `dims`, leaving this tensor untouched. The result
     * shares this tensor's data; only the handle's shape differs.
     *
     *   Tensor flat = t.reshape({M * N});   // t stays [M, N]
     */
    Tensor reshape(const std::vector<uint32_t>& dims) const
    {
        VAI_ASSERT(data_);
        size_t total = 1;
        for (auto d : dims) total *= d;
        VAI_ASSERT(numElements() == total);
        VAI_ASSERT(!isQuantDtype(dtype()) || quantScheme(dtype()).fits(dims));
        Tensor out = *this;
        out.shape_ = dims;
        return out;
    }

    /**
     * Reorder the dimensions, leaving this tensor untouched.
     *
     *   Tensor t = w.permute(1, 0);   // [in, out] -> [out, in]
     */
    template <typename... Ts>
    Tensor permute(Ts... Perms) const;

    /**
     * Cut the leading axis at each offset, yielding one more tensor than there
     * are offsets. Each piece owns its bytes — a tensor cannot alias another —
     * and keeps this tensor's dtype and trailing dimensions.
     *
     *   auto [q, k, v] = qkv.split(D, 2 * D);   // [3D, ...] -> three [D, ...]
     */
    template <typename... Ts>
    auto split(Ts... offsets) const;   // std::tuple, one Tensor per piece

    /**
     * Concatenate along the leading axis, the inverse of split(). Every tensor
     * must match this one's dtype and trailing dimensions; the result owns its
     * bytes.
     *
     *   Tensor gu = gate.concat(up);   // two [H, K] -> one [2H, K]
     */
    template <typename... Ts>
    Tensor concat(const Ts&... others) const;

    /**
     * Reinterpret the bound buffer as `dims` starting at element `baseOffset`,
     * leaving this tensor untouched. Unlike permute() / split(), the result
     * shares this tensor's buffer.
     *
     *   Tensor q = qkv.view(shape, 0);   // aliases qkv's buffer, no copy
     */
    Tensor view(const std::vector<uint32_t>& dims, uint32_t baseOffset) const
    {
        VAI_ASSERT(data_);

        Tensor out = *this;
        out.shape_ = dims;
        out.baseOffset_ = baseOffset;
        if (isQuantDtype(dtype()))
        {
            const QuantScheme scheme = quantScheme(dtype());
            VAI_ASSERT(scheme.fits(dims) && baseOffset >= baseOffset_);
            const size_t first = baseOffset - baseOffset_, count = out.numElements();
            VAI_ASSERT(first % scheme.elemPerScale == 0 && first + count <= numElements());
            const size_t quantsBehind = scheme.quantBytes(numElements() - first - count);
            const size_t scalesAhead = scheme.scaleBytes(first);
            VAI_ASSERT(scalesAhead % 4 == 0);   // the range is bound in 4-byte words
            VAI_ASSERT(scaleOffset_ + quantsBehind + scalesAhead <= UINT32_MAX);
            out.scaleOffset_ = uint32_t(scaleOffset_ + quantsBehind + scalesAhead);
        }
        VAI_ASSERT(!data_->buffer_ || out.byteOffset() + out.numBytes() <= data_->buffer_.buffer.size());
        return out;
    }

    uint64_t byteOffset() const
    {
        if (isQuantDtype(dtype()))
            return quantScheme(dtype()).quantBytes(baseOffset_);
        return uint64_t(baseOffset_) * bytesPerElement(dtype());
    }

    const std::vector<uint32_t>& shape() const
    {
        static const std::vector<uint32_t> emptyShape{};
        return data_ ? shape_ : emptyShape;
    }

    template <typename... Ts>
    bool isShapeOf(Ts... dims) const
    {
        static_assert((std::conjunction_v<std::is_integral<Ts>...>), "All dims must be integral types");
        if (!data_ || shape_.size() != sizeof...(Ts))
            return false;

        const uint32_t dimArray[] = { uint32_t(dims)... };

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return ((dimArray[Is] == shape_[Is] || dimArray[Is] == uint32_t(-1)) && ...);
        }(std::index_sequence_for<Ts...>{});
    }

    Dtype dtype() const
    {
        return data_ ? data_->dtype_ : Dtype::None;
    }

    size_t numElements() const
    {
        if (!data_ || shape_.empty()) return 0;
        size_t sz = 1; for (uint32_t dim : shape_) sz *= dim;
        return sz;
    }

    size_t numBytes() const
    {
        if (isQuantDtype(dtype()))
            return tensorBytes(dtype(), numElements()) + scaleOffset_;
        return tensorBytes(dtype(), numElements());
    }

    bool validShape() const
    {
        if (!data_ || shape_.empty()) return false;
        for (uint32_t dim : shape_) if (dim == 0) return false;
        return true;
    }

    bool hasHostData() const
    {
        return data_ && !data_->hostData_.empty();
    }

    // The host data is already on the device: a graph input skips its upload until a setter makes it new.
    bool hostUploaded() const { return data_ && data_->hostUploaded_; }

    const void* hostData() const
    {
        if (!data_ || data_->hostData_.empty()) return nullptr;
        return data_->hostData_.data();
    }

    bool gpuBufferBound() const
    {
        return data_ && data_->buffer_;
    }

    uint32_t baseOffset() const
    {
        return baseOffset_;
    }

    eva::BufferRange buffer() const
    {
        VAI_ASSERT(data_ && data_->buffer_);
        if (isQuantDtype(dtype()))   // in whole 4-byte words, which the scales end (SCALE_INDEX)
            return eva::BufferRange(data_->buffer_.buffer, byteOffset(), (numBytes() + 3) & ~size_t(3));
        return eva::BufferRange(data_->buffer_.buffer, byteOffset());
    }

    std::pair<NeuralNet*, uint64_t> lastSubmission() const
    {
        return data_ ? data_->lastSubmission_ : std::pair<NeuralNet*, uint64_t>{nullptr, 0};
    }

    // Copy device data into a host vector.
    Tensor& downloadToHost();

    // Copies a forward output out. As float, an Fp16 tensor is converted; any other T gets the stored bits.
    template <typename T = float>
    std::vector<T> getData()
    {
        static_assert(isHostType<T>, "getData: T is float, uint16_t (fp16 bits), int32_t or uint32_t");
        downloadToHost();

        if constexpr (std::is_same_v<T, float>)
        {
            if (dtype() != Dtype::Fp32)
            {
                std::vector<float> out(numElements());
                convertDtype(hostData(), dtype(), out.data(), Dtype::Fp32, out.size());
                return out;
            }
        }

        VAI_ASSERT(sizeof(T) == bytesPerElement(dtype()) && "getData<T>: sizeof(T) != element size");
        const T* values = static_cast<const T*>(hostData());
        return std::vector<T>(values, values + numElements());
    }

    // Returns only the pointer, unconverted: the values live until the next download, a setter or this tensor's end.
    template <typename T = float>
    const T* getRawData()
    {
        static_assert(isHostType<T>, "getRawData: T is float, uint16_t (fp16 bits), int32_t or uint32_t");
        VAI_ASSERT(sizeof(T) == bytesPerElement(dtype()) && "getRawData<T>: sizeof(T) != element size");
        return static_cast<const T*>(downloadToHost().hostData());
    }

private:
    // Engine-default pool for downloadToHost() readback buffers — not tied to any NeuralNet.
    static std::shared_ptr<BufferPool> pool();
};


// t << values is t.setData(values).
template <typename V>
inline Tensor& operator<<(Tensor& t, V&& values)
{
    return t.setData(std::forward<V>(values));
}

template <typename V>
inline Tensor& operator<<(Tensor&& t, V&& values)
{
    return t.setData(std::forward<V>(values));
}


template <typename... Ts>
inline Tensor Tensor::permute(Ts... Perms) const
{
    static_assert((std::conjunction_v<std::is_integral<Ts>...>), "All dims must be integral types");
    VAI_ASSERT(!isQuantDtype(dtype()));
    VAI_ASSERT(data_ && !data_->hostData_.empty());

    const uint32_t rank = shape_.size();
    VAI_ASSERT(sizeof...(Perms) == rank);
    VAI_ASSERT(((Perms < rank) && ...)); // Ensure all Perms are valid indices

    const uint32_t permutation[] = { static_cast<uint32_t>(Perms)... };

    for (size_t i = 0; i < rank; ++i)
        for (size_t j = i + 1; j < rank; ++j)
            VAI_ASSERT(permutation[i] != permutation[j]);

    std::vector<uint32_t> dstShape(shape_.size());
    for (size_t i = 0; i < shape_.size(); ++i)
        dstShape[i] = shape_[permutation[i]];

    std::vector<size_t> srcStrides(rank);
    srcStrides[rank - 1] = 1;
    for (int i = rank - 2; i >= 0; --i)
        srcStrides[i] = srcStrides[i + 1] * shape_[i + 1];

    std::vector<size_t> dstStrides(rank);
    dstStrides[rank - 1] = 1;
    for (int i = rank - 2; i >= 0; --i)
        dstStrides[i] = dstStrides[i + 1] * dstShape[i + 1];

    const size_t n = numElements();
    const size_t elemSize = bytesPerElement(data_->dtype_);
    const char* srcData = data_->hostData_.data();
    Tensor out(dstShape, data_->dtype_);
    out.data_->hostData_.allocate(n * elemSize);
    char* dstData = out.data_->hostData_.data();

    // A matrix transpose (e.g. a checkpoint's [in, out] linear) takes the tiled path.
    if (rank == 2 && permutation[0] == 1 && (elemSize == 2 || elemSize == 4))
    {
        transpose2d(srcData, dstData, shape_[0], shape_[1], elemSize);
        return out;
    }
    std::vector<uint32_t> srcIndices(rank);
    std::vector<uint32_t> dstIndices(rank);
    for (size_t linear = 0; linear < n; ++linear)
    {
        // linear → multi-dim
        size_t remaining = linear;
        for (uint32_t i = 0; i < rank; ++i)
        {
            srcIndices[i] = remaining / srcStrides[i];
            remaining %= srcStrides[i];
        }

        // permute index
        for (uint32_t i = 0; i < rank; ++i)
            dstIndices[i] = srcIndices[permutation[i]];

        // multi-dim → linear (permuted)
        size_t dstLinear = 0;
        for (uint32_t i = 0; i < rank; ++i)
            dstLinear += dstIndices[i] * dstStrides[i];

        std::memcpy(&dstData[dstLinear * elemSize], &srcData[linear * elemSize], elemSize);
    }
    return out;
}


template <typename... Ts>
inline auto Tensor::split(Ts... offsets) const
{
    static_assert((std::conjunction_v<std::is_integral<Ts>...>), "All offsets must be integral types");
    VAI_ASSERT(data_ && !data_->hostData_.empty());
    VAI_ASSERT(!shape_.empty());
    VAI_ASSERT(scaleOffset_ == 0);   // a view's host data is its parent's

    constexpr size_t count = sizeof...(Ts) + 1;
    const uint32_t bounds[count] = { static_cast<uint32_t>(offsets)..., shape_[0] };

    const size_t stride = (numElements() / shape_[0]) * bytesPerElement(data_->dtype_);

    std::array<Tensor, count> parts;
    uint32_t begin = 0;
    for (size_t i = 0; i < count; ++i)
    {
        // Offsets must ascend and stay inside the axis; the last bound is its end.
        VAI_ASSERT(begin < bounds[i] && bounds[i] <= shape_[0]);

        std::vector<uint32_t> shape = shape_;
        shape[0] = bounds[i] - begin;

        parts[i] = Tensor(shape, data_->dtype_);
        HostBuffer& piece = parts[i].data_->hostData_;
        piece.allocate(parts[i].numBytes());
        if (isQuantDtype(dtype()))
        {
            const size_t n = parts[i].numElements(), first = begin * (numElements() / shape_[0]);
            copyQuantized(quantScheme(dtype()), data_->hostData_.data(), numElements(), first, n, piece.data(), n, 0);
        }
        else
            std::memcpy(piece.data(), data_->hostData_.data() + begin * stride, piece.size());
        begin = bounds[i];
    }
    return std::apply([](auto&... part) { return std::make_tuple(std::move(part)...); }, parts);
}


template <typename... Ts>
inline Tensor Tensor::concat(const Ts&... others) const
{
    static_assert((std::conjunction_v<std::is_same<Ts, Tensor>...>), "All arguments must be Tensors");
    VAI_ASSERT(data_ && !data_->hostData_.empty());
    VAI_ASSERT(!shape_.empty());

    const Tensor* parts[] = { this, &others... };

    std::vector<uint32_t> shape = shape_;
    shape[0] = 0;
    for (const Tensor* p : parts)
    {
        VAI_ASSERT(p->data_ && !p->data_->hostData_.empty());
        VAI_ASSERT(p->scaleOffset_ == 0);   // a view's host data is its parent's
        VAI_ASSERT(p->data_->dtype_ == data_->dtype_);
        VAI_ASSERT(p->shape_.size() == shape_.size());
        for (size_t d = 1; d < shape_.size(); ++d)   // only the leading axis adds up
            VAI_ASSERT(p->shape_[d] == shape_[d]);

        shape[0] += p->shape_[0];
    }

    Tensor out(shape, data_->dtype_);
    out.data_->hostData_.allocate(out.numBytes());
    char* dstData = out.data_->hostData_.data();
    if (isQuantDtype(dtype()))
    {
        size_t first = 0;
        for (const Tensor* p : parts)
        {
            const size_t n = p->numElements();
            copyQuantized(quantScheme(dtype()), p->data_->hostData_.data(), n, 0, n, dstData, out.numElements(), first);
            first += n;
        }
    }
    else
    {
        for (const Tensor* p : parts)
        {
            std::memcpy(dstData, p->data_->hostData_.data() + p->byteOffset(), p->numBytes());
            dstData += p->numBytes();
        }
    }
    return out;
}

} // namespace vai

#endif   // VAI_ENGINE_TENSOR_H
