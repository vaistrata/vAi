#ifndef PRODUCTION_GEMMA3_DTYPES_H
#define PRODUCTION_GEMMA3_DTYPES_H

#include "net.h"

namespace model::production::gemma3 {

// base, with the language model's Linear weights converted to weightDtype. The table stays
// Qint8 at any quantized width, and the head is tied to it again. The vision tower stays float.
inline void quantizeLanguage(Net& net, vai::Dtype weightDtype)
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
inline void Net::tuneDtypes<"q8">(vai::DtypeTuner& tune)
{
    tuneDtypes<"base">(tune);
    quantizeLanguage(*this, vai::Dtype::Qint8);
}

template <>
inline void Net::tuneDtypes<"q4">(vai::DtypeTuner& tune)
{
    tuneDtypes<"base">(tune);
    quantizeLanguage(*this, vai::Dtype::Qint4);
}

}   // namespace model::production::gemma3

#endif   // PRODUCTION_GEMMA3_DTYPES_H
