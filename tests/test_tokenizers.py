from tokenizers import Tokenizer

# tokenizer = Tokenizer.from_file("../model/Qwen2.5-0.5B-Instruct/tokenizer.json")

# texts = [
#     "Hello world!",
#     "I love programming.",
#     "你好，世界！",
#     "Hello, 你好!",
# ]

# for text in texts:
#     ids = tokenizer.encode(text).ids
#     decoded = tokenizer.decode(ids)

#     print("=" * 50)
#     print("Text:   ", text)
#     print("IDs:    ", ids)
#     print("Decoded:", decoded)
# import json

# with open("../model/Qwen2.5-0.5B-Instruct//tokenizer.json", "r") as f:
#     tokenizer = json.load(f)

# merges = tokenizer["model"]["merges"]

# print("Merge count:", len(merges))

# for i, merge in enumerate(merges[:10]):
#     print(i, repr(merge))

# from collections import Counter

# counts = Counter(
#     len(merge.split(" "))
#     for merge in merges
# )

# print(counts)

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "../model/Qwen2.5-0.5B-Instruct",
    trust_remote_code=True
)

text = "你好，你是谁？"
print(tokenizer.encode(text, add_special_tokens=False))
text = "你好，<|im_start|>user<|im_end|>"

ids = tokenizer.encode(text, add_special_tokens=False)

print(ids)
'''
==================================================
Text:    Hello world!
IDs:     [9707, 1879, 0]
Decoded: Hello world!
==================================================
Text:    I love programming.
IDs:     [40, 2948, 15473, 13]
Decoded: I love programming.
==================================================
Text:    你好，世界！
IDs:     [108386, 3837, 99489, 6313]
Decoded: 你好，世界！
==================================================
Text:    Hello, 你好!
IDs:     [9707, 11, 220, 108386, 0]
Decoded: Hello, 你好!
'''