#ifndef PRODUCTION_LLAMA3_DTYPES_H
#define PRODUCTION_LLAMA3_DTYPES_H

#include "net.h"

namespace model::production::llama3 {

// The Linear weights converted to weightDtype. The table stays Qint8 at any quantized width,
// and the head is tied to it again.
inline void quantizeLinears(Net& net, vai::Dtype weightDtype)
{
    auto quantize = [&](vai::Node& lin) { lin["weight"] = vai::convert(lin["weight"], weightDtype); };

    net.embedding["weight"] = vai::convert(net.embedding["weight"], vai::Dtype::Qint8);
    net.lmHead["weight"] = net.embedding["weight"];
    for (auto& block : net.decoder.blocks)
    {
        quantize(block.mhAttn.projQ);
        quantize(block.mhAttn.projK);
        quantize(block.mhAttn.projV);
        quantize(block.mhAttn.projOut);
        quantize(block.ffn.gateValue);
        quantize(block.ffn.out);
    }
}

template <>
inline void Net::tuneDtypes<"q8">(vai::DtypeTuner&)
{
    quantizeLinears(*this, vai::Dtype::Qint8);
}

template <>
inline void Net::tuneDtypes<"q4">(vai::DtypeTuner&)
{
    quantizeLinears(*this, vai::Dtype::Qint4);
}

}   // namespace model::production::llama3

#endif   // PRODUCTION_LLAMA3_DTYPES_H
