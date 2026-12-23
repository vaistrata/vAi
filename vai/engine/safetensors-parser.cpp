#include "safetensors-parser.h"
#include "vai/utils/tiny-json.h"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>


namespace vai {

using namespace tinyjson;

struct TensorMeta
{
    std::string dtype;
    std::vector<uint32_t> shape;
    size_t dataOffset[2]; // start, end
    std::optional<QuantParams> quant;   // of a weight stored quantized: what attachQuantParams() gave it
};


struct FileCloser { void operator()(std::FILE* f) const { std::fclose(f); } };
using FilePtr = std::unique_ptr<std::FILE, FileCloser>;

// A 64-bit seek. The C standard types fseek's offset as long, which is 32 bits on
// Windows, so a checkpoint past 2GB needs each platform's own name for it.
#if defined(_WIN32)
    #define VAI_SEEK(file, offset)  _fseeki64((file), (long long)(offset), SEEK_SET)
#else
    #define VAI_SEEK(file, offset)  fseeko((file), (off_t)(offset), SEEK_SET)
#endif


struct SafetensorsParserImpl
{
    std::unordered_map<std::string, TensorMeta> tensors;
    FilePtr file;
    std::string path;
    std::thread::id owner = std::this_thread::get_id();
    size_t startOfData = 0;

    // The file stays open and only its header is buffered. Each tensor is read
    // straight into the tensor that asked for it, so the checkpoint never sits in
    // memory a second time.
    //
    // stdio rather than ifstream: fread reads at 3.1GB/s here where ifstream::read
    // stalls at 1.2GB/s, whatever its buffering. Splitting a shard into hundreds of
    // seek+read calls costs nothing measurable on NVMe.
    SafetensorsParserImpl(const char* safetensorsFilePath)
    {
        path = safetensorsFilePath;
        file.reset(std::fopen(safetensorsFilePath, "rb"));
        if (!file)
            throw std::runtime_error("Could not open Safetensors file: " + std::string(safetensorsFilePath));
        std::setvbuf(file.get(), nullptr, _IONBF, 0);

        // 1. Read header length (first 8 bytes)
        uint64_t headerLength = 0;
        if (std::fread(&headerLength, 1, sizeof(headerLength), file.get()) != sizeof(headerLength))
            throw std::runtime_error("Failed to read header length.");

        // 2. Read JSON header
        std::vector<char> headerStr(headerLength + 1, '\0');
        if (std::fread(headerStr.data(), 1, headerLength, file.get()) != headerLength)
            throw std::runtime_error("Failed to read header string.");

        // 3. Parse JSON header
        parseHeader(headerStr.data(), headerLength);

        startOfData = sizeof(headerLength) + headerLength;
    }

    void readInto(const TensorMeta& meta, void* dst) const
    {
        readInto(meta, dst, 0, meta.dataOffset[1] - meta.dataOffset[0]);
    }

    void readInto(const TensorMeta& meta, void* dst, size_t byteOffset, size_t byteCount) const
    {
        const size_t bytes = meta.dataOffset[1] - meta.dataOffset[0];
        if (byteOffset + byteCount > bytes)
            throw std::runtime_error("Tensor read runs past the end of the tensor.");
        readAt(handle(), startOfData + meta.dataOffset[0] + byteOffset, dst, byteCount);
    }

    // The opening thread reads through the parser's own handle; any other thread
    // through one of its own, kept for that thread's lifetime, so reads from
    // several threads at once never share a file position.
    std::FILE* handle() const
    {
        if (std::this_thread::get_id() == owner)
            return file.get();

        thread_local std::unordered_map<std::string, FilePtr> handles;
        FilePtr& own = handles[path];
        if (!own)
        {
            own.reset(std::fopen(path.c_str(), "rb"));
            if (!own)
                throw std::runtime_error("Could not reopen Safetensors file: " + path);
            std::setvbuf(own.get(), nullptr, _IONBF, 0);
        }
        return own.get();
    }

    static void readAt(std::FILE* f, size_t offset, void* dst, size_t byteCount)
    {
        if (VAI_SEEK(f, offset) != 0)
            throw std::runtime_error("Failed to seek to tensor data.");
        if (std::fread(dst, 1, byteCount, f) != byteCount)
            throw std::runtime_error("Failed to read tensor data.");
    }


    void parseHeader(char* data, size_t len)
    {
        sj_Reader r = sj_reader(data, len);
        sj_Value root = sj_read(&r);

        if (root.type != SJ_OBJECT)
            throw std::runtime_error("Invalid Safetensors: root is not object");

        sj_Value key, val;
        while (sj_iter_object(&r, root, &key, &val))
        {
            std::string keyStr(key.start, key.end);
            if (keyStr == "__metadata__")
                continue;

            if (val.type != SJ_OBJECT)
                throw std::runtime_error("Invalid tensor entry: " + keyStr);

            TensorMeta meta;
            sj_Value k2, v2;
            while (sj_iter_object(&r, val, &k2, &v2))
            {
                std::string field(k2.start, k2.end);

                if (field == "dtype" && v2.type == SJ_STRING)
                    meta.dtype = std::string(v2.start, v2.end);
                else if (field == "shape" && v2.type == SJ_ARRAY)
                {
                    sj_Value dim;
                    while (sj_iter_array(&r, v2, &dim))
                        if (dim.type == SJ_NUMBER)
                            meta.shape.push_back(static_cast<uint32_t>(std::strtoul(dim.start, nullptr, 10)));
                }
                else if (field == "data_offsets" && v2.type == SJ_ARRAY)
                {
                    sj_Value off;
                    int idx = 0;
                    while (sj_iter_array(&r, v2, &off) && idx < 2)
                        if (off.type == SJ_NUMBER)
                            meta.dataOffset[idx++] = std::strtoull(off.start, nullptr, 10);
                }
            }
            tensors[keyStr] = std::move(meta);
        }

        if (r.error)
            throw std::runtime_error(std::string("JSON parse error: ") + r.error);
    }

    const TensorMeta& getMeta(std::string_view key) const
    {
        auto it = tensors.find(std::string(key));
        if (it == tensors.end())
            throw std::out_of_range("Tensor key not found: " + std::string(key));
        return it->second;
    }
};


size_t SafetensorRef::bytesPerStored() const
{
    const std::string storedType = getDataType();
    if (storedType == "F32" || storedType == "I32")
        return 4;
    if (storedType == "F16" || storedType == "BF16")
        return 2;
    if (storedType == "I8")
        return 1;
    return 0;
}


bool SafetensorRef::storedFloat() const
{
    const std::string storedType = getDataType();
    return storedType == "F32" || storedType == "F16" || storedType == "BF16";
}


SafetensorsParser::~SafetensorsParser() = default;
SafetensorsParser::SafetensorsParser(const char* safetensorsFilePath)
    : pImpl_(std::make_unique<SafetensorsParserImpl>(safetensorsFilePath))
{
}


std::vector<std::string> SafetensorsParser::getTensorNames() const
{
    std::vector<std::string> names;
    names.reserve(pImpl_->tensors.size());
    for (const auto& [key, _] : pImpl_->tensors)
        names.push_back(key);
    return names;
}


std::vector<uint32_t> SafetensorsParser::getShape(std::string_view key) const
{
    const TensorMeta& meta = pImpl_->getMeta(key);
    return meta.quant ? meta.quant->weightShape : meta.shape;
}


std::string SafetensorsParser::getDataType(std::string_view key) const
{
    return pImpl_->getMeta(key).dtype;
}


size_t SafetensorsParser::byteSize(std::string_view key) const
{
    const auto& meta = pImpl_->getMeta(key);
    const size_t bytes = meta.dataOffset[1] - meta.dataOffset[0];

    const size_t numElements = std::accumulate(meta.shape.begin(), meta.shape.end(), size_t(1), std::multiplies<size_t>());
    const size_t elemBytes = (*this)[key].bytesPerStored();
    if (elemBytes == 0)
        throw std::runtime_error("Unsupported dtype: " + meta.dtype);
    if (bytes != numElements * elemBytes)
        throw std::runtime_error("Data size mismatch for " + meta.dtype + " tensor.");

    return bytes;
}


void SafetensorsParser::readInto(std::string_view key, void* dst) const
{
    pImpl_->readInto(pImpl_->getMeta(key), dst);
}


void SafetensorsParser::readInto(
    std::string_view key, void* dst, size_t byteOffset, size_t byteCount) const
{
    pImpl_->readInto(pImpl_->getMeta(key), dst, byteOffset, byteCount);
}


std::optional<QuantDeclaration> declaredQuantization(const std::string& dir)
{
    const std::string path = dir + "/config.json";
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return std::nullopt;

    std::string text{ std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>() };
    if (text.find("\"quantization") == std::string::npos)
        return std::nullopt;

    std::string method, format;
    std::vector<uint32_t> weightBits;
    bool declared = false;
    bool transforms = false;

    sj_Reader r = sj_reader(text.data(), text.size());
    sj_Value root = sj_read(&r), key, config;
    while (root.type == SJ_OBJECT && sj_iter_object(&r, root, &key, &config))
    {
        const std::string name(key.start, key.end);
        if (config.type != SJ_OBJECT || (name != "quantization" && name != "quantization_config"))
            continue;

        declared = true;
        if (name == "quantization")
        {
            method = "mlx";   // MLX's key: refused below as a method that is not read
            continue;
        }

        sj_Value k, v;
        while (sj_iter_object(&r, config, &k, &v))
        {
            const std::string field(k.start, k.end);
            if (field == "quant_method" && v.type == SJ_STRING)
                method = std::string(v.start, v.end);
            else if (field == "format" && v.type == SJ_STRING)
                format = std::string(v.start, v.end);
            else if (field == "transform_config" && v.type == SJ_OBJECT)
            {
                sj_Value k2, groups, k3, group;
                while (sj_iter_object(&r, v, &k2, &groups))
                    if (std::string(k2.start, k2.end) == "config_groups" && groups.type == SJ_OBJECT)
                        while (sj_iter_object(&r, groups, &k3, &group))
                            transforms = true;
            }
            else if (field == "config_groups" && v.type == SJ_OBJECT)
            {
                sj_Value k2, group, k3, v3, k4, v4;
                while (sj_iter_object(&r, v, &k2, &group))
                    while (group.type == SJ_OBJECT && sj_iter_object(&r, group, &k3, &v3))
                        if (std::string(k3.start, k3.end) == "weights" && v3.type == SJ_OBJECT)
                            while (sj_iter_object(&r, v3, &k4, &v4))
                                if (std::string(k4.start, k4.end) == "num_bits" && v4.type == SJ_NUMBER)
                                    std::from_chars(v4.start, v4.end, weightBits.emplace_back());
            }
        }
    }
    if (r.error)
        throw std::runtime_error("JSON parse error in " + path + ": " + r.error);
    if (!declared)
        return std::nullopt;

    std::string unread;
    if (method != "compressed-tensors")
        unread = "method \"" + method + "\"";
    else if (transforms)   // matrices to multiply by as the model runs
        unread = "transform_config";
    else if (format != "dense" && format != "int-quantized" && format != "pack-quantized")
        unread = "format \"" + format + "\"";
    if (!unread.empty())
        throw std::runtime_error("Unsupported quantization in " + path + ": " + unread);
    if (format == "dense")
        return std::nullopt;
    return QuantDeclaration{ std::move(method), std::move(format), std::move(weightBits) };
}


// The one of the declared widths that packs K quants a row into `columns` words: 0 if none or several do.
static uint32_t packedBits(const std::vector<uint32_t>& weightBits, uint32_t K, uint32_t columns)
{
    uint32_t bits = 0, fits = 0;
    for (uint32_t b = 1; b <= 8; ++b)
        if (std::ranges::count(weightBits, b) && (uint64_t(K) + 32 / b - 1) / (32 / b) == columns)
            bits = b, ++fits;
    return fits == 1 ? bits : 0;
}


// The weight's [N, K] from its <name>_shape tensor: empty if that is not there, or its rows are not the words'.
static std::vector<uint32_t> packedShape(const std::optional<SafetensorRef>& dims, const std::vector<uint32_t>& words)
{
    int64_t shape[2] = {};
    if (dims && dims->getDataType() == "I64" && dims->getShape() == std::vector<uint32_t>{ 2 })
        dims->readInto(shape);
    if (words.size() != 2 || shape[0] != words[0] || shape[1] < 1 || shape[1] > UINT32_MAX)
        return {};
    return { uint32_t(shape[0]), uint32_t(shape[1]) };
}


// int-quantized: a weight's quants are the I8 tensor <name>. pack-quantized: they are 32-bit words under
// <name>_packed, its shape is under <name>_shape, and <name> becomes a tensor of this file.
std::vector<std::string> SafetensorsParser::attachQuantParams(
    const QuantDeclaration& declared, const std::unordered_map<std::string, const SafetensorsParser*>& tensors)
{
    auto refuse = [&](const std::string& name, const char* why) {
        throw std::runtime_error("Unsupported quantization in " + pImpl_->path + ": " + name + why);
    };

    std::vector<std::string> names;
    const std::string_view suffix = "_packed";
    for (const std::string& key : getTensorNames())
    {
        if (tensors.at(key) != this)   // another file serves this key
            continue;

        const SafetensorRef ref = (*this)[key];
        const std::string type = ref.getDataType();
        const bool packed = type == "I32" && key.ends_with(suffix);
        if (type != "I8" && !packed)
            continue;

        const std::string name = packed ? key.substr(0, key.size() - suffix.size()) : key;
        auto part = [&](const char* of) -> std::optional<SafetensorRef> {
            const auto it = tensors.find(name + of);
            return it == tensors.end() ? std::nullopt : std::optional((*it->second)[name + of]);
        };
        const auto scales = part("_scale");
        if (!scales)
            continue;
        if (!scales->storedFloat())
            refuse(name, " has scales that are not floats");

        std::vector<uint32_t> shape = ref.getShape();
        uint32_t bits = 8;
        if (packed)
        {
            const std::vector<uint32_t> words = shape;
            shape = packedShape(part("_shape"), words);
            if (shape.empty())
                refuse(name, " is not packed as [N, K]");
            bits = packedBits(declared.weightBits, shape[1], words[1]);
            if (bits == 0)
                refuse(name, " fits none, or several, of the declared bit widths");
        }

        // Zero points: one a scale, stored as the quants are, a stored element holding that many rows
        // of a column.
        const auto zeroPoints = part("_zero_point");
        if (zeroPoints)
        {
            const size_t perStored = packed ? 32 / bits : 1;
            std::vector<uint32_t> zeroShape = scales->getShape();
            if (!zeroShape.empty())
                zeroShape[0] = uint32_t((zeroShape[0] + perStored - 1) / perStored);
            if (zeroPoints->getDataType() != type || zeroPoints->getShape() != zeroShape)
                refuse(name, " has zero points that do not fit it");
        }

        // The weight takes the header facts of the tensor that holds its quants, so its type, bytes and reads
        // are that tensor's; only its shape is its own.
        TensorMeta weight = pImpl_->getMeta(key);
        weight.quant = QuantParams{ *scales, zeroPoints, shape, bits };
        pImpl_->tensors.insert_or_assign(name, std::move(weight));
        names.push_back(name);
    }
    return names;
}


std::optional<QuantParams> SafetensorsParser::getQuantParams(std::string_view key) const
{
    return pImpl_->getMeta(key).quant;
}


int QuantParams::perScale() const
{
    if (weightShape.size() != 2)
        return 0;

    const std::vector<uint32_t> scaleShape = scales.getShape();
    if (scaleShape.size() == 2 && scaleShape[0] == weightShape[0] && scaleShape[1] != 0 &&
        weightShape[1] % scaleShape[1] == 0)
        return int(weightShape[1] / scaleShape[1]);
    if (std::all_of(scaleShape.begin(), scaleShape.end(), [](uint32_t d) { return d == 1; }))
        return int(weightShape[1]);   // one scale for it all covers a row, and every row
    return 0;
}


} // namespace vai
