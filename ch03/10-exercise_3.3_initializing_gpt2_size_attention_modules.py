# Exercise 3.3 Initializing GPT-2 size attention modules
# Using the 'MultiHeadAttention' class, initialize a multi-head attention module that 
# has the same number of attention heads as the smalles GPT-2 modle (12 attention
# heads). Also ensure that you use the respective input and output embedding sizes
# similar to GPT-2 (768 dimensions). Not that the smalles GPT-2 model supports a 
# context length of 1,024 tokens.

# Smallest GPT-2 properties:
# - 117 million parameters
# - 12 attention heads
# - context vector embedding size of 768
# - embedding sizes of token inputs and context embeddings are the same (d_in = d_out)

from self_attention import MultiHeadAttention
import torch

torch.manual_seed(123)

# batch_size, context_length, d_in = batch.shape
d_in, d_out = 768, 768
context_length = 1024
num_heads = 12

torch.manual_seed(123)
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads)
print(mha)
# mha.
# context_vecs = mha(batch)

# # print(context_vecs)
# print("context_vecs.shape:", context_vecs.shape)
