import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

# Exercise 2.1 Byte pair encoding of unknown words

input = "Akwirw ier"
# input = "it really depends."
print(f"Input: '{input}'")

## print the individual token ids 
token_ids = tokenizer.encode(input, allowed_special={"<|endoftext|>"})
print("Token IDs:", token_ids)

## then, call 'decode' on each of the resulting integers in the list to produce the mapping of token -> token_id

token_mappings = {tokenizer.decode([t]): t for t in token_ids}
print("Token ID mappingss:", token_mappings)

## lastly, call the decode method on the token IDs to check whether it can reconstruct the original input

decoded_tokens = [tokenizer.decode([t]) for t in token_ids]
print("Decoded individual Token IDs:", decoded_tokens)

print(f"Decoded Token IDs: '{tokenizer.decode(token_ids)}'")

