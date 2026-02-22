from self_attention import MultiHeadAttentionWrapper, MultiHeadAttention
import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89], # Your     (x^1)
     [0.55, 0.87, 0.66], # journey  (x^2)
     [0.57, 0.85, 0.64], # starts   (x^3)
     [0.22, 0.58, 0.33], # with     (x^4)
     [0.77, 0.25, 0.10], # one      (x^5)
     [0.05, 0.80, 0.55]] # step     (x^6)
)

batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape)

torch.manual_seed(123)
# context_length = batch.shape[1] # This is the number of tokens
# d_in, d_out = 3, 2

batch_size, context_length, d_in = batch.shape
d_out = 2

mha = MultiHeadAttentionWrapper(
    d_in, d_out, context_length, 0.0, num_heads=2
)

# Exercise 3.2: 
#   change the input so that the output context vectors are 2 dimensional instead of 4 dimensional.
#   while keeping num_heads=2:
# mha = MultiHeadAttentionWrapper(
#     d_in, 1, context_length, 0.0, num_heads=2
# )

context_vecs = mha(batch)

print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)

torch.manual_seed(123)
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)

print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)
