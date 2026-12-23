/*=============================================================================
  Written by   oneway@vaistrata.com
  Brief        Checkpoint and the loadWeights<"...">() entry point.
=============================================================================*/

#ifndef VAI_ENGINE_WEIGHTS_H
#define VAI_ENGINE_WEIGHTS_H

#include "fixed-string.h"
#include "safetensors-parser.h"
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vai {

/////////////////////////////////////////////////////////////////////////////////////////
// Checkpoint - the shards of one checkpoint folder, read by tensor name
//
// A large checkpoint is published in more than one file, so a key is served by
// whichever shard carries it. Every *.safetensors in the folder is opened, which
// makes a single-file export the one-shard case rather than a separate path.
/////////////////////////////////////////////////////////////////////////////////////////
class Checkpoint
{
    std::vector<std::unique_ptr<vai::SafetensorsParser>> shards_;
    std::unordered_map<std::string, const vai::SafetensorsParser*> owner_;

public:
    explicit Checkpoint(const std::string& dir)
    {
        for (const auto& entry : std::filesystem::directory_iterator(dir))
        {
            if (entry.path().extension() != ".safetensors")
                continue;

            auto& shard = shards_.emplace_back(
                std::make_unique<vai::SafetensorsParser>(entry.path().string().c_str()));
            for (const std::string& key : shard->getTensorNames())
                owner_.emplace(key, shard.get());
        }

        if (owner_.empty())
            throw std::runtime_error("no *.safetensors under " + dir);

        // The weights the folder's config.json declares stored quantized: each shard finds its own.
        if (const std::optional<vai::QuantDeclaration> declared = vai::declaredQuantization(dir))
            for (const auto& shard : shards_)
                for (const std::string& name : shard->attachQuantParams(*declared, owner_))
                    owner_.insert_or_assign(name, shard.get());
    }

    bool contains(std::string_view key) const { return owner_.contains(std::string(key)); }

    vai::SafetensorRef operator[](std::string_view key) const
    {
        auto it = owner_.find(std::string(key));
        if (it == owner_.end())
            throw std::runtime_error("checkpoint has no tensor " + std::string(key));
        return (*it->second)[key];
    }
};

} // namespace vai

// Load `model`'s weights from the checkpoint distributed by `Name`. Declared
// only — each model ships its own specializations (models/<impl>/<model>/), which
// also own the download location and the on-disk path of that checkpoint.
// An unimplemented (model, distributor) pair fails at link time.
template <vai::FixedString Name, typename Model>
void loadWeights(Model& model);

#endif   // VAI_ENGINE_WEIGHTS_H
