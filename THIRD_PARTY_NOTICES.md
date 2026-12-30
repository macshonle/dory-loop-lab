# Sources and notices

## Reversal Blocking

[The pointer benchmark](looplab/pointers.py) adapts the compact vocabulary, generator, prompt and scoring conventions of [smart-pigsy/reversal-blocking-cot](https://github.com/smart-pigsy/reversal-blocking-cot/tree/54482a764bc34c1f3ba4fe3beca39d64767e38b3) under the [Apache License 2.0](LICENSE-Reversal-Blocking.txt). Changes include a standalone subset of the generator, Dory 2.0 formatting, MLX and PyTorch evaluation, and paired depth summaries.

## Dory 2.0

[The PyTorch backbone](looplab/backbone.py) follows the tensor layout and implementation of [NetProjects' MLX Dory 2.0](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16/blob/af684721c4ab7e71eb63fb60b70146f2faae8aa5/dory2.py). Changes include a PyTorch implementation of full-sequence recurrence, weight loading, intervention hooks, activation checkpointing and a tiny synthetic configuration. The upstream code notice follows.

The [MLX controls](looplab/mac_controls.py), [adapted blocks](looplab/mac_adapters.py), [GDP prefill](looplab/mac_s0.py) and [GDP offset readout](looplab/mac_offset.py) also follow the above Dory implementation. They add routed and static updates, a differentiable initial state, a checkpointed backward pass and read-only offsets for cached inference.

## MIT License

Copyright (c) 2026 NetProjects

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## External resources

* [NVIDIA Nemotron-Labs Dory 2.0 4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), copyright NVIDIA Corporation. The [NetProjects conversion](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16) identifies the original revision as `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`. Review the [OpenMDW 1.1 license](https://openmdw.ai/license/1-1/) and included model notices. The fetcher retrieves LICENSE and NOTICE with the model. No weights, trained deltas or tokenizer are distributed here.
* Training and evaluation corpora are separate downloads. Follow the terms and attribution requirements for each source in [DATA.md](DATA.md) and [QA.md](QA.md). Keep token arrays and benchmark material local.
* This is an independent research project. The upstream implementation notice above applies to that code. No project-wide license is supplied here.
