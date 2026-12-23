#ifndef VAI_ENGINE_SAFETENSORS_PARSER_H
#define VAI_ENGINE_SAFETENSORS_PARSER_H

#include <vector>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <cstdint>

namespace vai {

struct SafetensorsParserImpl;
class SafetensorsParser;
struct QuantParams;

struct SafetensorRef
{
    const SafetensorsParser* parser;
    std::string key;

    std::vector<uint32_t> getShape() const;
    std::string getDataType() const;
    size_t byteSize() const;
    void readInto(void* dst) const;
    void readInto(void* dst, size_t byteOffset, size_t byteCount) const;

    bool storedFloat() const;        // F32, F16 or BF16
    size_t bytesPerStored() const;   // an element as the file holds it: 0 for a type that is not read

    bool storedQuantized() const;
    std::optional<QuantParams> getQuantParams() const;
    size_t elementsPerStored() const;   // an int8 is one quant, a 32-bit word 32 / bits of them
};

// What a checkpoint says of a weight it stores quantized, beside the tensor that holds its quants.
struct QuantParams
{
    SafetensorRef scales;
    std::optional<SafetensorRef> zeroPoints;   // one for each scale, stored the way the quants are
    std::vector<uint32_t> weightShape;         // [N, K], which is not the shape of the words that pack it
    uint32_t bits;                             // of a quant: a stored element wider than that holds several

    int perScale() const;   // a row's elements one scale covers: K / G for [N, G], K for one scale in all, 0 neither
};

// What a checkpoint folder's config.json declares of the weights it stores quantized.
struct QuantDeclaration
{
    std::string method;                 // "compressed-tensors"
    std::string format;                 // "int-quantized", "pack-quantized"
    std::vector<uint32_t> weightBits;   // the bit widths its weight schemes give
};

// What the config.json of the folder `dir` declares. None when it declares no quantization or stores its
// weights as floats ("dense"); a declaration that is not read throws.
std::optional<QuantDeclaration> declaredQuantization(const std::string& dir);


class SafetensorsParser
{
    std::unique_ptr<SafetensorsParserImpl> pImpl_;

public:
    SafetensorsParser(const char* safetensorsFilePath);
    ~SafetensorsParser();

    std::vector<std::string> getTensorNames() const;

    SafetensorRef operator[](std::string_view key) const
    {
        return { this, std::string(key) };
    }

    // The shape in the file's header: for a weight stored quantized, the weight's [N, K].
    std::vector<uint32_t> getShape(std::string_view key) const;
    std::string getDataType(std::string_view key) const;

    // Bytes this tensor occupies in the file, as stored.
    size_t byteSize(std::string_view key) const;

    // Read this tensor straight from the file into dst, which must hold
    // byteSize(key) bytes. Nothing is buffered in between.
    void readInto(std::string_view key, void* dst) const;

    // ... or byteCount of it from byteOffset, for a caller that wants one run of
    // the leading axis and not the rest.
    void readInto(std::string_view key, void* dst, size_t byteOffset, size_t byteCount) const;

    // Finds the weights this file stores quantized, as `declared` says, and serves each under its own name.
    // `tensors` is every tensor key of the folder and the parser that holds it, since a weight's scales, zero
    // points or shape may lie in another file: call it once every file is open. Returns the names.
    std::vector<std::string> attachQuantParams(
        const QuantDeclaration& declared, const std::unordered_map<std::string, const SafetensorsParser*>& tensors);

    // What attachQuantParams() gave `key`: none for a tensor that is not a weight stored quantized.
    std::optional<QuantParams> getQuantParams(std::string_view key) const;
};


inline std::vector<uint32_t> SafetensorRef::getShape() const { return parser->getShape(key); }
inline std::string SafetensorRef::getDataType() const { return parser->getDataType(key); }
inline size_t SafetensorRef::byteSize() const { return parser->byteSize(key); }
inline void SafetensorRef::readInto(void* dst) const { parser->readInto(key, dst); }
inline void SafetensorRef::readInto(void* dst, size_t byteOffset, size_t byteCount) const
{
    parser->readInto(key, dst, byteOffset, byteCount);
}
inline bool SafetensorRef::storedQuantized() const
{
    return getQuantParams().has_value();
}
inline std::optional<QuantParams> SafetensorRef::getQuantParams() const
{
    return parser->getQuantParams(key);
}
inline size_t SafetensorRef::elementsPerStored() const
{
    const std::optional<QuantParams> params = getQuantParams();
    return params ? 8 * bytesPerStored() / params->bits : 1;
}

} // namespace vai

#endif   // VAI_ENGINE_SAFETENSORS_PARSER_H
