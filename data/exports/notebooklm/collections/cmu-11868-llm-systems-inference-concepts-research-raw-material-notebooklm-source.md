# cmu-11868-llm-systems-inference-concepts-research — Collection: raw-material

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-21`) | Files: 41

## Source: `raw-material/auto-ingested/146.txt`

SOURCE_URL: https://mlsys.org/Conferences/doc/2018/146.pdf

=== PAGE 1/3 ===
Compiling machine learning programs via high-level tracing
Roy Frostig∗
Google Brain
frostig@google.com
Matthew James Johnson∗
Google Brain
mattjj@google.com
Chris Leary
Google
leary@google.com
ABSTRACT
We describe JAX, a domain-specific tracing JIT compiler for gen-
erating high-performance accelerator code from pure Python and
Numpy machine learning programs. JAX uses the XLA compiler
infrastructure to generate optimized code for the program subrou-
tines that are most favorable for acceleration, and these optimized
subroutines can be called and orchestrated by arbitrary Python.
Because the system is fully compatible with Autograd, it allows
forward- and reverse-mode automatic differentiation of Python
functions to arbitrary order. Because JAX supports structured con-
trol flow, it can generate code for sophisticated machine learning
algorithms while maintaining high performance. We show that by
combining JAX with Autograd and Numpy we get an easily pro-
grammable and highly performant ML system that targets CPUs,
GPUs, and TPUs, capable of scaling to multi-core Cloud TPUs.
1 INTRODUCTION
Unlocking machine FLOPs has powered the explosion of progress
in machine learning. Since the landmark work of AlexNet on dual-
GPUs [5], the field has come a long way both in the number of
FLOPs available to researchers and the ease with which these FLOPs
can be harnessed. The JAX compiler aims to push further in this di-
rection, enabling researchers to write Python programs—leaning on
familiar and convenient libraries like Numpy [12] for numerics and
Autograd [6] for automatic differentiation—that are automatically
compiled and scaled to leverage accelerators and supercomputers.
The two goals of maximizing access to machine FLOPs and of
facilitating research-friendly programmability are often in tension.
Dynamic languages like Python offer convenient programming [1,
8] but are too unconstrained to enable optimized code generation.
Meanwhile, effective hardware acceleration requires much more
static information [13, 14]. Emerging supercomputer platforms
like the NVIDIA DGX-1 and the Google Cloud TPU present new
hardware capabilities that magnify the programmability challenge.
We can start to address this tension with an empirical observa-
tion: ML workloads often consist of large, accelerable, pure-and-
statically-composed (PSC) subroutines orchestrated by dynamic
logic. Roughly speaking, a function is pure when it does not have
side effects. It is statically-composed, relative to a set of primitive
functions, when it can be represented as a static data dependency
graph on those primitives. Provided the primitive functions are
themselves accelerable, e.g. when they comprise array-level nu-
merical kernels and restricted control flow, PSC routines are prime
candidates for acceleration: they delineate chunks of the original
Python program from which all unused dynamism can be stripped
out.
The JAX system is a just-in-time (JIT) compiler that generates
code for PSC subroutines via high-level tracing together with the
∗Equal contributions
import autograd.numpy as np
from autograd import grad
from jax import jit_ps
def predict(params, inputs):
for W, b in params
outputs = np.dot(inputs, W) + b
inputs = np.tanh(outputs)
return outputs
def loss(params, inputs, targets):
preds = predict(params, inputs)
return np.sum((preds - targets)**2)
grad_fun = jit_ps(grad(loss)) # Compiled gradient-of-loss function
Listing 1: A basic fully-connected neural network with JAX.
XLA compiler infrastructure. Tracing in JAX is high-level both in
the sense (i) that it is implemented as user-level code within the
source language, rather than as part of the source language’s im-
plementation, and (ii) that the trace primitives are not VM-level op-
erations on basic data, but rather library-level numerical functions
on array-level data, like matrix multiplies, convolutions, reductions
along axes, elementwise operations, and multidimensional indexing
and slicing [2, 9, 11].
JAX is built atop the same tracing library used within Autograd,
which, being designed for self-closure, recognizes its own oper-
ations as primitives. JAX also has Numpy’s numerical functions
among its primitives. As a result, it generates code for Python func-
tions written in familiar Numpy and that involve arbitrary-order
forward- and reverse-mode automatic differentiation. On the back
end, JAX uses XLA for arra

## Source: `raw-material/auto-ingested/1910-02054.txt`

SOURCE_URL: https://arxiv.org/pdf/1910.02054.pdf

=== PAGE 1/24 ===
ZeRO: Memory Optimizations Toward Training Trillion
Parameter Models
Samyam Rajbhandari∗, Jeﬀ Rasley∗, Olatunji Ruwase, Yuxiong He
{samyamr, jerasley, olruwase, yuxhe}@microsoft.com
Abstract
Large deep learning models oﬀer signiﬁcant accuracy gains, but training billions to trillions of
parameters is challenging. Existing solutions such as data and model parallelisms exhibit funda-
mental limitations to ﬁt these models into limited device memory, while obtaining computation,
communication and development eﬃciency. We develop a novel solution, Zero Redundancy
Optimizer (ZeRO), to optimize memory, vastly improving training speed while increasing the
model size that can be eﬃciently trained. ZeRO eliminates memory redundancies in data- and
model-parallel training while retaining low communication volume and high computational
granularity, allowing us to scale the model size proportional to the number of devices with
sustained high eﬃciency. Our analysis on memory requirements and communication volume
demonstrates: ZeRO has the potential to scale beyond 1 Trillion parameters using today’s
hardware.
We implement and evaluate ZeRO: it trains large models of over 100B parameter with
super-linear speedup on 400 GPUs, achieving throughput of 15 Petaﬂops. This represents an
8x increase in model size and 10x increase in achievable performance over state-of-the-art. In
terms of usability, ZeRO can train large models of up to 13B parameters (e.g., larger than
Megatron GPT 8.3B and T5 11B) without requiring model parallelism which is harder for
scientists to apply. Last but not the least, researchers have used the system breakthroughs
of ZeRO to create the world’s largest language model (17B parameters) with record breaking
accuracy.
1 Extended Introduction
Deep Learning (DL) models are becoming larger, and the increase in model size oﬀers signiﬁcant
accuracy gain. In the area of Natural Language Processing (NLP), the transformers have paved
way for large models like Bert-large (0.3B) [1], GPT-2 (1.5B) [2], Megatron-LM (8.3B) [3], T5
(11B) [4]. To enable the continuation of model size growth from 10s of billions to trillions of
parameters, we experience the challenges of training them - they clearly do not ﬁt within the
memory of a single device, e.g., GPU or TPU, and simply adding more devices will not help
scale the training.
Basic data parallelism (DP) does not reduce memory per device, and runs out of mem-
ory for models with more than 1.4B parameters on current generation of GPUs with 32 GB
memory. Other existing solutions such as Pipeline Parallelism (PP), Model Parallelism (MP),
∗Equal Contributors
1
arXiv:1910.02054v3  [cs.LG]  13 May 2020

=== PAGE 2/24 ===
CPU-Oﬄoading, etc, make trade-oﬀs between functionality, usability, as well as memory and
compute/communication eﬃciency, but all of which are crucial to training with speed and scale.
Among diﬀerent existing solution for training large models, MP is perhaps the most promis-
ing. The largest models in the current literature, the 11B T5 model [4], and Megatron-LM
8.3B [3], were both powered by model parallelism, implemented in Mesh-Tensorﬂow [5] and
Megatron-LM[3], respectively. However, MP cannot scale much further beyond these models
sizes. MP splits the model vertically, partitioning the computation and parameters in each layer
across multiple devices, requiring signiﬁcant communication between each layer. As a result,
they work well within a single node where the inter-GPU communication bandwidth is high,
but the eﬃciency degrades quickly beyond a single node [3]. We tested a 40B parameter model
using Megatron-LM across two DGX-2 nodes and observe about 5 T f lops per V100 GPU (less
than 5% of hardware peak).
So, how can we overcome the limitations of existing solutions and train large models more
eﬃciently? To answer this question, we ﬁrst analyze the full spectrum of memory consumption
of the existing systems on model training and classify it into two parts: 1) For large models,
the majority of the memory is occupied by model states which include the optimizer states
(such as momentum and variances in Adam [6]), gradients, and parameters. 2) The remaining
memory is consumed by activation, temporary buﬀers and unusable fragmented memory, which
we refer to collectively as residual states. We develop ZeRO— Zero Redundancy Optimizer
— to optimize memory eﬃciency on both while obtaining high compute an

## Source: `raw-material/auto-ingested/2201-05596.txt`

SOURCE_URL: https://arxiv.org/pdf/2201.05596.pdf

=== PAGE 1/31 ===
DeepSpeed-MoE: Advancing Mixture-of-Experts Inference
and Training to Power Next-Generation AI Scale
Samyam Rajbhandari, Conglong Li, Zhewei Yao, Minjia Zhang, Reza Yazdani
Aminabadi, Ammar Ahmad Awan, Jeﬀ Rasley, and Yuxiong He
Microsoft
Abstract
As the training of giant dense models hits the boundary on the availability and capabil-
ity of the hardware resources today, Mixture-of-Experts (MoE) models become one of the
most promising model architectures due to their signiﬁcant training cost reduction com-
pared to a quality-equivalent dense model. Its training cost saving is demonstrated from
encoder-decoder models (prior works) to a 5x saving for auto-aggressive language models
(this work along with parallel explorations). However, due to the much larger model size
and unique architecture, how to provide fast MoE model inference remains challenging
and unsolved, limiting its practical usage. To tackle this, we present DeepSpeed-MoE,
an end-to-end MoE training and inference solution as part of the DeepSpeed library, in-
cluding novel MoE architecture designs and model compression techniques that reduce
MoE model size by up to 3.7x, and a highly optimized inference system that provides 7.3x
better latency and cost compared to existing MoE inference solutions. DeepSpeed-MoE
oﬀers an unprecedented scale and eﬃciency to serve massive MoE models with up to 4.5x
faster and 9x cheaper inference compared to quality-equivalent dense models. We hope
our innovations and systems help open a promising path to new directions in the large
model landscape, a shift from dense to sparse MoE models, where training and deploying
higher-quality models with fewer resources becomes more widely possible.
1 Introduction
In the last three years, the largest trained model has increased in size by over 1000x, from
a few hundred million parameters to half a trillion parameters (Megatron-Turing NLG 530B).
Improvements in model quality with size suggest that this trend will continue, with larger model
sizes bringing better model quality.
However, sustaining the growth in model size is getting more and more diﬃcult due to the
increasing compute requirements. For example, the largest single dense model in existence as of
Dec 2021, the Megatron-Turing NLG 530B model, took around 3 months to train on over 2000
A100 GPUs on the NVIDIA Selene Supercomputer, consuming over 3 million GPU hours [2].
Another 3 to 5 times of increase in dense model size would be infeasible within a reasonable
timeframe.
Given the exorbitant compute resources required to train the state-of-art models, a natural
question to ask is: “Is it possible to make non-trivial improvement to model quality without
This paper is published at ICML 2022 [1]: https://proceedings.mlr.press/v162/rajbhandari22a. Author
contributions listed at the end of paper.
1
arXiv:2201.05596v2  [cs.LG]  21 Jul 2022

=== PAGE 2/31 ===
increasing the compute cost?” Or equivalently, “Is it possible to produce model with similar
quality using 3 to 5 times less resources?”
There have been numerous eﬀorts to reduce the compute requirements to train large mod-
els without sacriﬁcing model quality. To this end, architectures based on Mixture-of-Experts
(MoE) [3, 4, 5] have paved a promising path, enabling sub-linear compute requirements with
respect to the model parameters and allowing for improved model quality without increasing
training cost. However, MoE based models have their own set of challenges that limit their use
in a wide range of real world scenarios:
• Limited Scope The scope of MoE based models in the NLP area is primarily limited
to encoder-decoder models and sequence-to-sequence tasks, with limited work done in
exploring its application in other domains. Application of MoE to auto-regressive natural
language generation (NLG) like GPT-3 and MT-NLG 530B, where the compute cost of
training state-of-art language models can be orders of magnitude higher than for encoder-
decoder models, is less explored.
• Massive Memory Requirements While MoE models require less compute to achieve
the same model quality as their dense counterparts, they need signiﬁcantly more number
of parameters. For example, the MoE based Switch-Base model has 10x more parameters
than T5-large (7.4B vs 0.74B) and still it does not have the same model quality when
compared across a wide range of downstream tasks [5]. In other words, MoE based models
have a much lower

## Source: `raw-material/auto-ingested/2205-14135.txt`

SOURCE_URL: https://arxiv.org/pdf/2205.14135.pdf

=== PAGE 1/34 ===
FlashAttention: Fast and Memory-Eﬃcient Exact Attention
with IO-Awareness
Tri Dao†, Daniel Y. Fu†, Stefano Ermon†, Atri Rudra‡, and Christopher Ré†
†Department of Computer Science, Stanford University
‡Department of Computer Science and Engineering, University at Buﬀalo, SUNY
{trid,danfu}@cs.stanford.edu, ermon@stanford.edu, atri@buffalo.edu,
chrismre@cs.stanford.edu
June 24, 2022
Abstract
Transformers are slow and memory-hungry on long sequences, since the time and memory complexity
of self-attention are quadratic in sequence length. Approximate attention methods have attempted
to address this problem by trading oﬀ model quality to reduce the compute complexity, but often do
not achieve wall-clock speedup. We argue that a missing principle is making attention algorithms IO-
aware—accounting for reads and writes between levels of GPU memory. We propose FlashAttention,
an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes
between GPU high bandwidth memory (HBM) and GPU on-chip SRAM. We analyze the IO complexity
of FlashAttention, showing that it requires fewer HBM accesses than standard attention, and is
optimal for a range of SRAM sizes. We also extend FlashAttention to block-sparse attention, yielding
an approximate attention algorithm that is faster than any existing approximate attention method.
FlashAttention trains Transformers faster than existing baselines: 15% end-to-end wall-clock speedup
on BERT-large (seq. length 512) compared to the MLPerf 1.1 training speed record, 3× speedup on
GPT-2 (seq. length 1K), and 2.4× speedup on long-range arena (seq. length 1K-4K). FlashAttention
and block-sparse FlashAttention enable longer context in Transformers, yielding higher quality models
(0.7 better perplexity on GPT-2 and 6.4 points of lift on long-document classiﬁcation) and entirely new
capabilities: the ﬁrst Transformers to achieve better-than-chance performance on the Path-X challenge
(seq. length 16K, 61.4% accuracy) and Path-256 (seq. length 64K, 63.1% accuracy).
1 Introduction
Transformer models [82] have emerged as the most widely used architecture in applications such as natural
language processing and image classiﬁcation. Transformers have grown larger [5] and deeper [83], but
equipping them with longer context remains diﬃcult [80], since the self-attention module at their heart
has time and memory complexity quadratic in sequence length. An important question is whether making
attention faster and more memory-eﬃcient can help Transformer models address their runtime and memory
challenges for long sequences.
Many approximate attention methods have aimed to reduce the compute and memory requirements of
attention. These methods range from sparse-approximation [51, 74] to low-rank approximation [12, 50, 84],
and their combinations [3, 9, 92]. Although these methods reduce the compute requirements to linear or
near-linear in sequence length, many of them do not display wall-clock speedup against standard attention
and have not gained wide adoption. One main reason is that they focus on FLOP reduction (which may not
correlate with wall-clock speed) and tend to ignore overheads from memory access (IO).
In this paper, we argue that a missing principle is making attention algorithms IO-aware [1]—that is,
carefully accounting for reads and writes to diﬀerent levels of fast and slow memory (e.g., between fast GPU
on-chip SRAM and relatively slow GPU high bandwidth memory, or HBM [45], Figure 1 left). On modern
1
arXiv:2205.14135v2  [cs.LG]  23 Jun 2022

=== PAGE 2/34 ===
FlashAttention
Memory Hierarchy with
Bandwidth & Memory Size
Attention on GPT-2
FlashAttentionPyTorch
Time (ms)
Matmul
Mask
Softmax
Dropout
Matmul
Fused
Kernel
Q: N x d V: N X d
KT: d x N
QKT: N x N
sm(QKT)V: N x d
Outer Loop
Copy Block to SRAM
Copy
Outer Loop
Copy
Inner Loop
Compute Block
on SRAM
Output to HBM
Inner Loop
Inner Loop
Outer Loop
GPU
SRAM
GPU
HBM
Main Memory
(CPU DRAM)
SRAM: 19 TB/s (20 MB)
HBM: 1.5 TB/s (40 GB)
DRAM: 12.8 GB/s
                (>1 TB)
0
5
10
15
Figure 1: Left: FlashAttention uses tiling to prevent materialization of the large 𝑁×𝑁 attention matrix
(dotted box) on (relatively) slow GPU HBM. In the outer loop (red arrows), FlashAttention loops through
blocks of the K and V matrices and loads them to fast on-chip SRAM. In each block, FlashAttention
loops over blocks of Q matrix (blue arrows), loading them to SRAM

## Source: `raw-material/auto-ingested/llmsys-01-intro-14e74a426e4a7e3ed485a026e1f65b70.txt`

SOURCE_URL: https://llmsystem.github.io/llmsystem2026spring/assets/files/llmsys-01-intro-14e74a426e4a7e3ed485a026e1f65b70.pdf

=== PAGE 1/51 ===
11868/11968
Large Language Model Systems
Lei Li
1

=== PAGE 2/51 ===
2
2020
2023
2024
2000
NN LM
2018
BERT
2022

=== PAGE 3/51 ===
3
Scale of LLMs
Transformer
GPT1
GPT2
GPT3 Gopher
PALM
GPT4
LLaMA3.1
DeepSeek-v3
Qwen3
Kimi K2
0
0
1
10
100
1,000
10,000
2016 2017 2018 2019 2020 2021 2022 2023 2024 2025
size(B)

=== PAGE 4/51 ===
• Understand key techniques for modern LLM systems
o How much resources do you need to train a 100B model?
• Engineering skills to implement key components for LLM 
systems
o Fast CUDA kernel for LLM
o Scalable training system
o Efficient inference
• Innovation: discover opportunities and solve new critical 
challenges in LLM system research
Learning Objective of This Course

=== PAGE 5/51 ===
• Capabilities of LLMs
• Mathematical Foundations 
• Challenges in LLM Systems
• Logistics
5
Outline

=== PAGE 6/51 ===
6
create a viral tweet about my Large language model systems 
course at Carnegie Mellon University (CMU, in Pittsburgh). Please 
refer to the course description at 
https://llmsystem.github.io/llmsystem2025fall/
Ready to build the future of AI? 
This Fall at CMU: "Large Language Model Systems" 
Dive into LLM design, implementation & scaling.
Tackle cutting-edge topics like agents, fine-tuning & efficiency.
Learn in the AI innovation hub: Pittsburgh.
Details Here
#AI #LLM #CMU #TechInnovation

=== PAGE 7/51 ===
LLM
Translate
Polish Email
Summarize
Answer daily life questions
Math Calculation
Write Code
7

=== PAGE 8/51 ===
Translation
8
Google MT
 ChatGPT/GPT4

=== PAGE 9/51 ===
• https://github.com/Ads-cmu/WhatsApp-Llama
• Train on your WhatsApp chat data (about 10 chat histories 
are adequate), about a couple hours
• Generate responses to mimic user style
9
ChatBot to Mimic a User

=== PAGE 10/51 ===
Rewrite Text with Style
Please write the following sentence in Yoda's style. Here are a few 
examples. 
You have much to learn. -> Much to learn, you still have. 
I would say you have found someone, hmmm? -> Found someone, you 
have, I would say, hmmm? 
You should not drive that fast. ->
Drive that fast, you should not.

=== PAGE 11/51 ===
Commonsense Reasoning
Fill in the blank: Steven was disgusted that Robert chose to cook pork 
for dinner, because _ was a vegetarian.
"option1": "Steven",                           "option2": "Robert"
The correct answer is "Steven"

=== PAGE 12/51 ===
Math Reasoning
12
Roger has 4 tennis balls. He buys 2 more cans of tennis balls. Each 
can has 3 tennis balls. How many tennis balls does he have now?
Roger initially has 4 tennis balls. When he buys 2 more cans of tennis 
balls, and each can has 3 tennis balls, he adds 2 cans * 3 tennis balls 
per can = 6 tennis balls to his collection.
So, Roger now has a total of 4 initial tennis balls + 6 newly purchased 
tennis balls = 10 tennis balls.

=== PAGE 13/51 ===
13
ChatGPT scored between a B- and B on the MBA exam.

=== PAGE 14/51 ===
The Circored process produces direct reduced iron in Latin America. The production 
process starts with a pile of iron ore fines. The ore is moved through seven process steps 
before it emerges as finished direct-reduced-iron briquettes. The steps and their capacities 
are as follows:
• Pre-Heater: 60 tons per hour 
• Lock Hoppers: 55 tons per hour 
• First reactor: this reactor holds up to 14 tons of iron and iron needs to spend 15 minutes in 
the reactor 
• Second reactor: this reactor holds up to 200 tons of iron and iron needs to spend 4 hours 
in the reactor 
• Flash heater: 62.5 tons per hour 
• Discharge: 59 tons per hour 
• Briquetting: three machines of 27.5 tons per hour each 
Where in the process is the bottleneck and what is the overall process capacity? Justify 
your answer.
Christian Terwiesch. Would Chat GPT3 Get a Wharton MBA? 2023.

=== PAGE 15/51 ===
To identify the bottleneck in the Circored process and the overall process capacity, we need to 
look at the capacities of each step. The bottleneck in any production process is the step with 
the lowest throughput rate, as it limits the rate at which the entire system can operate.
Here are the capacities given:
1.Pre-Heater: 60 tons per hour
2.Lock Hoppers: 55 tons per hour
3.First Reactor: Holds 14 tons total; each batch takes 15 minutes, so its rate is 
14 tons0.25 hours=56 tons per hour0.25 hours14 tons​=56 tons per hour
4.Second Reactor: Holds 200 tons total; each batc

## Source: `raw-material/auto-ingested/llmsys-02-gpu-programming-c64a0141b96a1f384db7f6717ed8e039.txt`

SOURCE_URL: https://llmsystem.github.io/llmsystem2026spring/assets/files/llmsys-02-gpu-programming-c64a0141b96a1f384db7f6717ed8e039.pdf

=== PAGE 1/36 ===
GPU Programming
Lei Li

=== PAGE 2/36 ===
P 𝑥1..𝑇 = ෑ
t=1
T
P(xt+1|x1..t)
Recap: (Autoregressive) Language Model
2
bridges
corn
0.6
0.02 
𝑃(𝑥𝑡|𝑥<𝑡)
Decoder
[BOS]      Pgh      is          a          city        of
Pgh          is       a         city        of

=== PAGE 3/36 ===
3
Recap: Scaling of LLMs 
(the need for system optimization)
Transformer
GPT1
GPT2
GPT3 Gopher
PALM
GPT4
LLaMA3.1
DeepSeek-v3
Qwen3
Kimi K2
0
0
1
10
100
1,000
10,000
2016 2017 2018 2019 2020 2021 2022 2023 2024 2025
size(B)

=== PAGE 4/36 ===
• Programming model
o relies on good abstraction
• Latency/Throughput
o Data movement
o Computation vs memory
• Reliability
• Security
4
Recap: Important Topics in LLM systems

=== PAGE 5/36 ===
• Neural Network Layer and low-level operators
• Components of A GPU Server
• GPU Architecture
• Program Execution on GPU
5
Outline

=== PAGE 6/36 ===
Classifying the sentiment of online movie reviews. (Positive, 
negative, neutral)
6
Text Classification
Spider-Man is an almost-perfect extension of the 
experience of reading comic-book adventures.
It was a boring! It was a waste of a movie to even be 
made. It should have been called a family reunion.

=== PAGE 7/36 ===
• Neural network layers
o Embedding (lookup table)
o Linear 
o Relu
o Average pooling
o Softmax
7
A Simple Feedforward Neural Network
Linear
Relu
Linear
Softmax
Embedding
“It is a good movie”
Avg

=== PAGE 8/36 ===
• Matrix multiplication
• Element-wise ops (add, scale, relu)
• Reduce ops (sum, avg)
• Efficient computation requires GPUs 
8
Low-level Computing Operators
Linear
Relu
Linear
Softmax
Embedding
“It is a good movie”
Avg

=== PAGE 9/36 ===
• Neural Network Layer and low-level operators
• Components of A GPU Server
• GPU Architecture
• Program Execution on GPU
9
Outline

=== PAGE 10/36 ===
A Modern Computing Server
10
A Sample Config (my lab)
• CX4860s-EK9 4U server
• 2x AMD EPYC 9354 CPU
• 16x 64GB DDR5 mem
• 4x Intel D7 P5520 
15.36TB Gen4 NVMe 
SSD
• 8x Nvidia A6000 48GB
• 4x 2slot NVLink

=== PAGE 11/36 ===
Communication
11
GPU-to-GPU
• NVLink 112.5 GB/s
• PCIe Gen4 32 GB/s 
(16 lanes x 2 GB/s per 
lane)

=== PAGE 12/36 ===
Modern Computing Server Architecture
12
Why is it relevant? 
Considering moving gradients from one GPU to another 
(in data parallel)

=== PAGE 13/36 ===
Computing Devices
13
CPU
 GPU
Intel Xeon 
8593Q
64cores
128threads
2.2GHz
320MB L3
AMD EPYC 9754
128cores
256threads
2.25GHz
256MB L3
FPGA
Nvidia A6000
10,752 cores
48GB
38.7 TFLOPS
More powerful than the #1 
supercomputer in 2001

=== PAGE 14/36 ===
• Neural Network Layer and low-level operators
• Components of A GPU Server
• GPU Architecture
• Program Execution on GPU
14
Outline

=== PAGE 15/36 ===
Architecture Blackwell Hopper Ampere
GPU Name NVIDIA B200 NVIDIA H100 NVIDIA A100
FP64 37 teraFLOPS 34 teraFLOPS 9.7 teraFLOPS
FP64 Tensor Core 37 teraFLOPS 67 teraFLOPS 19.5 teraFLOPS
FP32 75 teraFLOPS 67 teraFLOPS 19.5 teraFLOPS
FP32 Tensor Core 2.2 petaFLOPS 989 teraFLOPS 312 teraFLOPS
FP16/BF16 Tensor Core 4.5 petaFLOPS 1979 teraFLOPS 624 teraFLOPS
INT8 Tensor Core 9 petaOPs 3958 teraOPs 1248 teraOPs
FP8 Tensor Core 9 petaFLOPS 3958 teraFLOPS -
FP4 Tensor Core 18 petaFLOPS - -
GPU Memory 192GB HBM3e 80GB HBM3 80GB HBM2e
Memory Bandwidth Up to 7.7TB/s 3.2TB/s 2TB/s 15
GPU Lineup

=== PAGE 16/36 ===
GPU Architecture
16
Nvidia RTX A6000
(GA102)
84 SMs 
(Streaming 
Multiprocessors)
12 memory 
controller (32bit 
ea.) total 384bit.
6MB L2 cache.

=== PAGE 17/36 ===
H100 Architecture
17
132/114 SMs, 80G HBM3

=== PAGE 18/36 ===
4 partitions per SM, each with 32 
cores ➔ 32 threads each
128 cores per SM
64KB register per partition (fastest 
to access)
128KB shared L1 cache per SM
128 FP32 operations in one cycle
18
Streaming Multiprocessor

=== PAGE 19/36 ===
4 partitions per SM, each with 32 
cores ➔ 32 threads each
128 cores per SM
64KB register per partition (fastest 
to access)
256KB shared L1 cache per SM
19
H100 SM

=== PAGE 20/36 ===
20
New in H100, FP8 operations

=== PAGE 21/36 ===
CPU (AMD EPYC 9754) GPU (A6000)
num. threads 256 10752
clock 2.25 GHz 1.8 GHz
compute 576 GFlops 38.7 TFlops
Power 360W 300W
21
CPU vs. GPU

=== PAGE 22/36 ===
• Neural Network Layer and low-level operators
• Components of A GPU Server
• GPU Architecture
• Program Execution on GPU
22
Outline

=== PAGE 23/36 ===
• CPU – host
o Run norm

## Source: `raw-material/auto-ingested/llmsys-03-gpu-programming2-b82b6ffdf554494747d00ce7ac606c3b.txt`

SOURCE_URL: https://llmsystem.github.io/llmsystem2026spring/assets/files/llmsys-03-gpu-programming2-b82b6ffdf554494747d00ce7ac606c3b.pdf

=== PAGE 1/32 ===
GPU Programming
Lei Li

=== PAGE 2/32 ===
• GPU is composed of 
o streaming processing units (SMs)
▪ each with four partitions of 32 cores
▪ shared L1 cache 
o memory
o L2 cache: share with all SMs
• Threads organized in
o grid of thread blocks
o each block is divided into warps 
running on one SM.
2
Recap
Grid GPU
Warp
1
Thread Block
Warp
1
Warp
2
Warp
3
Warp
4
SM
partition1

=== PAGE 3/32 ===
H100 Architecture
3
132/114 SMs, 80G HBM3

=== PAGE 4/32 ===
4 partitions per SM, each with 32 
cores ➔ 32 threads each
128 cores per SM
64KB register per partition (fastest 
to access)
256KB shared L1 cache per SM
4
H100 SM

=== PAGE 5/32 ===
5
New in H100, FP8 operations

=== PAGE 6/32 ===
https://llmsystem.github.io/llmsystemhomework/assignment_1
/
recommend to use PSC. Other platform is not guaranteed.  
Due date: Jan 28, 2026. 
Late policy: 
https://llmsystem.github.io/llmsystem2026spring/docs/Logistic
s#late-day-policy
6
Assignment 1

=== PAGE 7/32 ===
Reminder: start form your project team (2-3 students)
Submit your team member names by 2/18/2026
project proposal due 2/27/2026
Initial ideas for project (feel free to form your own): 
https://llmsystem.github.io/llmsystem2026spring/docs/Project
s 
7
Course Project

=== PAGE 8/32 ===
• Basic GPU CUDA operations
o memory management
o creating threads
o defining kernel functions for arithmetics
• Matrix/Tensor Computation on GPU
8
Outline

=== PAGE 9/32 ===
• Each kernel is a function (program) that runs on GPU
• Program itself is serial
• Can simultaneously run many (10k) threads at the same 
time
• Using thread index to compute on right portion of data
9
CUDA Kernel

=== PAGE 10/32 ===
• CPU invokes kernel grid
• Thread blocks in grid distributed 
to SMs
• Execute concurrently
o Each SM runs multiple thread 
blocks
o Each core runs one thread from 
one thread block
10
Running GPU kernel
Grid
Thread 
Block
Thread 
Block
Thread 
Block
GPU
SM SM SM
SM SM SM

=== PAGE 11/32 ===
CPU-GPU Data Movement
11
GPU
GPU Memory
SM SM SM
84
CPU
System Memory
PCIe
32 GB/s
768GB/s64~512GB/s

=== PAGE 12/32 ===
• CPU allocates GPU memory: cudaMalloc
• CPU copies data to GPU memory (host to device): 
cudaMemcpy
• CPU launches GPU kernels
• CPU copies results from GPU (device to host): cudaMemcpy
• Freeing GPU memory cudaFree
12
CUDA Operations

=== PAGE 13/32 ===
Allocate GPU Memory
13
cudaError_t cudaMalloc(void** devPtr, size_t size)
devPtr- Pointer to allocated device memory
size- Requested allocation size in bytes
int *dA;
cudaMalloc(&dA, n * sizeof(int));
float *dB;
cudaMalloc(&dB, n * sizeof(float));
The allocated mem is accessible by all threads
devPtr: 
12
GPU memory
CPU mem
12 13 14 15 16
306
&devPtr 
306

=== PAGE 14/32 ===
• donot forgot!
cudaError_t cudaFree(void *devPtr); 
Parameters
devPtr: A device pointer to the memory you want to free. 
14
Free GPU memory

=== PAGE 15/32 ===
• Each thread has private registers (fastest to access)
• Each thread block has shared memory
o Visible to all threads in a block
o __shared__
• All threads can access global gpu memory
o Persistent across kernel launches in the same app
15
GPU memory

=== PAGE 16/32 ===
Data Movement
16
cudaError_t cudaMemcpy(void* dst, const void* src, 
size_t count, cudaMemcpyKind kind)
Parameters: 
dst: Destination memory address
src: Source memory address
count: Size in bytes to copy
kind: Type of transfer, cudaMemcpyHostToDevice or 
cudaMemcpyDeviceToHost
cudaMemcpy(dGPU, hCpu, n * sizeof(int), cudaMemcpyHostToDevice);
Copy data from devices: cpu to gpu, gpu to cpu

=== PAGE 17/32 ===
New in H100: Tensor Memory Accelerator 
(TMA)
17
void cuda::memcpy_async(void* destination, void const* source, 
Shape size, cuda::barrier<Scope, CompletionFunction>& barrier);
barrier.wait()

=== PAGE 18/32 ===
Asynchronous execution in Hopper GPU
18

=== PAGE 19/32 ===
• Both host and device code in same .cu file
• Indicate where the code will run
19
Declaration of Host/Device function
keyword call on execute on
__global__ host (cpu) device (gpu)
__device__ device (gpu) device (gpu)
__host__ host host

=== PAGE 20/32 ===
Defining Functions to be executed on GPU
20
__global__ void VecAddKernel(int* A, int* B, int* C, int n) {
int i = blockDim.x * blockIdx.x + threadIdx.x;
if (i < n) {
C[i] = A[i] + B[i];
}
}
int main() {
 VecAddKernel<<<1, N>>>(A, B, C, N);
}
Define kernel function

## Source: `raw-material/auto-ingested/llmsys-04-gpu-acceleration-48ffa5768ba62c54138f0a71ca2b68b8.txt`

SOURCE_URL: https://llmsystem.github.io/llmsystem2026spring/assets/files/llmsys-04-gpu-acceleration-48ffa5768ba62c54138f0a71ca2b68b8.pdf

=== PAGE 1/47 ===
GPU Acceleration
Lei Li

=== PAGE 2/47 ===
2
Programming Massively Parallel Processors (4th ed)
https://learning.oreilly.com/library/view/programming-
massively-
parallel/9780323984638/?sso_link=yes&sso_link_from
=cmu-edu
CUDA Programming Guide (from Nvidia)
https://docs.nvidia.com/cuda/cuda-programming-guide

=== PAGE 3/47 ===
• Tiling (Chap 5)
• Memory parallelism (Chap 5 & 6)
• Sparse Matrix Multiplication
• cuBLAS
3
Outline: GPU Acceleration techniques

=== PAGE 4/47 ===
A100 80G PCIe
FP32 19.5 TFLOPS
Tensor Float 32 156 TFLOPS
GPU Memory Bandwidth 1,935 GB/s
4
Memory Access Efficiency is Critical
• How many FP32 operations per second
o may also be bounded by memory load/store
• Compute-to-global-memory-access-ratio
o the number of FLOPs performed for each byte access from the 
GPU global memory

=== PAGE 5/47 ===
• Grid
o four thread blocks (2x2)
o each block with 4 threads (2x2)
• Assuming every thread is 
responsible for calculating one 
element of result matrix P.
dim3 dimBlock(2, 2);
dim3 dimGrid(2, 2);
5
Memory Access in Matrix Multiplication

=== PAGE 6/47 ===
__global__ void MatMulKernel(float *a, float *b, float *c, int N) {
 // Compute each thread's global row and col index -> output: (i, j)
 int row = blockIdx.y * blockDim.y + threadIdx.y;
 int col = blockIdx.x * blockDim.x + threadIdx.x;
 if (row >= N || col >= N) return;
 float Pvalue = 0.0;
 for (int k = 0; k < N; k++) {
  Pvalue += a[row * N + k] * b[k * N + col];
 }
 c[row * N + col] = Pvalue;
}
6
Example: simple matrix multiplication
1 FP32 multiply
1 FP32 add
2 global memory access 
of FP32 (=4B)
compute-to-global-
memory-access: 
2 / (2 * 4) = 0.25 FLOP/B

=== PAGE 7/47 ===
• How much computation is based on memory access?
o 1935G * 0.25 FLOP/B = 483.75 GFLOPs
o 483.75GFLOPs = 2.48% of peak FP32 ops
o 483.75GFLOPs = 0.3% of peak Tensor FP32 ops
• Memory-bound program 
o computation limited by data transfer rate from memory 7
Peak Computation on A100
A100 80G PCIe
FP32 19.5 TFLOPS
Tensor Float 32 156 TFLOPS
GPU Memory Bandwidth 1,935 GB/s

=== PAGE 8/47 ===
8
Memory Access Efficiency
…
SM
Core
Control
Core
Core Core
Core Core
Core Core
SM
Core
Control
Core
Core Core
Core Core
Core Core
SM
Core
Control
Core
Core Core
Core Core
Core Core
L2 Cache
Global Memory
Registers
Shared 
Memory L1 Cache
Constant Cache
Registers
Shared 
Memory L1 Cache
Constant Cache
Registers
Shared 
Memory L1 Cache
Constant Cache
≈1 cycle
≈5 cycles
≈5 cycles
≈500 cycles

=== PAGE 9/47 ===
C[i] = A[i] + B[i];
GPU Instructions:
  ld.global.f32 %f1, [%rd1]; // Load A[i] 
  ld.global.f32 %f2, [%rd2]; // Load B[i] 
  
  add.f32 %f3, %f1, %f2; // Perform fp32 addition 
  
  st.global.f32 [%rd3], %f3; // Store result
9
Loading vs Computing
500 cycle
500 cycle
1 cycle
Loading data takes more time than actual computation!

=== PAGE 10/47 ===
10
CUDA Device Memory Model

=== PAGE 11/47 ===
Variable declaration Memory Scope Lifetime
int var;    Register Thread Grid
int varArr[N]; Local Thread Grid
__device__ __shared__  int SharedVar; Shared Block Grid
__device__             int GlobalVar; Global Grid Application
__device__ __constant__ int constVar; Constant Grid Application
11
Access Device Memory

=== PAGE 12/47 ===
Opportunity to speedup: Reuse loaded data
12
N
N
𝐶 = 𝐴 × 𝐵
A
B
C
N
N
N
N
threads in the thread block may 
use the same data

=== PAGE 13/47 ===
Opportunity to speedup: Reuse loaded data
13
N
N
𝐶 = 𝐴 × 𝐵
A
B
C
N
N
N
N
threads in the thread block may 
use the same data

=== PAGE 14/47 ===
Step 1 (simultaneously)
load the first tile of each input matrix 
to shared memory
each thread in the thread block loads 
one element
wait for loading __syncthreads()
14
Tiling for Matrix Multiplication
N
N
𝐶 = 𝐴 × 𝐵
A
B
C
N
N
N
N

=== PAGE 15/47 ===
Step 2 
each thread in the thread block 
computes the partial sum from the 
tiles in shared memory, threads wait 
for each other to finish
__syncthreads()
15
Tiling for Matrix Multiplication
N
N
𝐶 = 𝐴 × 𝐵
Atile
Btitle
C
N
N
N
N

=== PAGE 16/47 ===
Step 3 (simultaneously)
load the next tile of each input matrix 
to shared memory
each thread in the thread block loads 
one element
16
Tiling for Matrix Multiplication
N
N
𝐶 = 𝐴 × 𝐵
A
B
C
N
N
N
N

=== PAGE 17/47 ===
Step 4 
each thread in the thread block 
updates the partial sum from the tiles 
in shared memory, threads wait for 
each other t
