# Profiling

vAi can measure each node's GPU execution time. It records timestamps before and after the node's `run()`, then reads and accumulates them after the forward pass ends.

## 1. Enabling profiling

A model net sets its tags by specializing `defineProfileTags<"name">()`. This is the only place nodes are tagged.

```cpp
struct Net : public vai::NeuralNet
{
    ...

    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;
};

template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    for (auto& b : decoder.blocks)
        tag(b.mhAttn.attn, "Attn");
}
```

The provided models keep their specializations in `profile.h`, so a file that calls `enableProfile()` must include it.

Calling `enableProfile()` puts the tags of `"profile0"` on the nodes and turns profiling on. Without the call, there is no additional cost.

```cpp
net.enableProfile();
```


## 2. Nodes with the same tag are combined

Times for nodes with the same tag are summed.

```cpp
for (auto& b : decoder.blocks)
{
    tag(b.norm1, "LayerNorm");
    tag(b.norm2, "LayerNorm");
}
```

With 12 blocks, the times of 24 nodes appear in one `LayerNorm` row.

A `.` in a tag groups entries into a hierarchy.

```cpp
tag(b.mhAttn.projQKV, "Linear.[768x2304]");
tag(b.mhAttn.projOut, "Linear.[768x768]");
```

In this case, times are listed by shape under `Linear`, and the parent shows the sum of its children.

## 3. Multiple forward passes are averaged

Measurements accumulate after each forward pass, and `printProfile()` prints the average across the recorded forward passes.

```cpp
for (int i = 0; i < 5; ++i)   // Warmup
    net(inDict);

net.resetProfileRecords();   // Discard warmup records

for (int i = 0; i < 10; ++i)
    net(inDict);

net.printProfile();          // Average over 10 passes
```

Initial runs can include one-time costs such as shader compilation or buffer preparation, so measure after a warmup. Use `resetProfileRecords()` to clear all accumulated records and start measuring again.

## 4. Output and resetting records

```text
=== Per-node GPU profile (avg over 10 iters) ===
  ├── Conv1x1bn                 :  28.1411 ms  (15.05%)  ██████
  │   ├── [1024x256@80]         :   3.5974 ms  ( 1.92%)  █
  │   └── [1280x512@40]         :   4.7626 ms  ( 2.55%)  █
  ├── Conv3x3s1                 : 129.6934 ms  (69.36%)  ████████████████████████████
  OTHER (untagged)              :   6.1002 ms  ( 3.25%)
  TOTAL (full forward)          : 187.5394 ms
```

| Item    | Meaning |
| ------- | ---------------------- |
| `ms`    | Average GPU time per forward pass |
| `%`     | Percentage of `TOTAL` |
| `TOTAL` | GPU time for the entire forward pass |
| `OTHER` | Time spent in untagged sections |

When `OTHER` is large, much of the time is spent in sections that have not been tagged yet.

By default, `printProfile()` resets accumulated records after printing. Use `printProfile(false)` to inspect intermediate results while keeping the records.

The default behavior makes it easy to measure two phases with the same tags separately, such as prefill and decode.

```cpp
net(inDict);
net.printProfile();          // Print prefill results and reset records

for (int i = 0; i < maxNewTokens; ++i)
    net(inDict);

net.printProfile();          // Print only the decode phase
```

Because the first print resets the records, the second print includes only the measurements accumulated during decode.

## 5. Choosing a profile

A net can have one specialization per name, and `enableProfile<"name">()` picks one. A name with no specialization is a compile error.

```cpp
net.enableProfile<"profile1">();   // Measure with the tags of defineProfileTags<"profile1">()
```

`disableProfile()` removes every tag, which turns profiling off.

Both can be called during measurement. The changes take effect when the command buffer is re-recorded on the next forward pass.

Changing the tag configuration resets existing records so measurements of different targets are not mixed into one average.

## 6. Reading a value

The average GPU time for a specific tag can also be read as a number without printing.

```cpp
double ms = net.getGpuTimeMs("Linear.[768x2304]");
```

`getGpuTimeMs()` looks up the full tag as a single name, without interpreting `.` as a hierarchy. For a hierarchical tag, pass its exact full name, such as `"Linear.[768x2304]"`, rather than `"Linear"`.

It returns `0.0` if the tag does not exist or no forward pass has been recorded yet.

## 7. Notes

`printProfile()`, `getGpuTimeMs()`, and `resetProfileRecords()` internally wait for the previous forward pass to finish before reading GPU timestamps. Calling them on every iteration of a measurement loop can serialize execution, so call them outside the loop where possible.

Profiling adds timestamp commands before and after each tagged node. Measurements are at node granularity: even if a node dispatches multiple kernels, the entire node is measured as one section.

## 8. API summary

| API                                         | Role |
| ------------------------------------------- | ----------------------- |
| `Net::defineProfileTags<Name>(tag)`         | Specialized per name by a model net to set its tags |
| `NeuralNet::enableProfile<Name>()`          | Put that name's tags on and turn profiling on; the default name is `"profile0"` |
| `NeuralNet::disableProfile()`               | Remove all tags |
| `NeuralNet::resetProfileRecords()`          | Reset accumulated records |
| `NeuralNet::printProfile(withResetRecords)` | Print averages; reset records after printing by default |
| `NeuralNet::getGpuTimeMs(tag)`              | Return the average GPU time for a specific tag |
