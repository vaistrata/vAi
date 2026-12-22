{ { 41, 1536, 6144 }, AmdStrixPick{ 64, 32, 64, 32, 16, 256, 1, 0, 64, prefetchVec } },
{ { 156, 2048, 12288 }, Linear::RadvPick{ 128, 32, 128, 64, 32, 1, Linear::LaneOrder::MFirst, true } },
{ { 41, 6144, 1536 }, Linear::RadvPick{ 128, 16, 64, 128, 16, 0, Linear::LaneOrder::MFirst, true }, true },
{ { 561, 2048, 2048 }, AmdStrixPick{ 64, 128, 128, 64, 32, 128, 1, 0, 32, stream }, true, Dtype::Fp16 },
