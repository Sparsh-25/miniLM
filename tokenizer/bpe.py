import regex as re
from collections import Counter

def merge(word, pair): # merge_word((b'h', b'u', b'g', b's'), (b'u', b'g'))   # (b'h', b'ug', b's')
    res=[]
    merged = pair[0]+pair[1]
    # print(merged)
    i=0
    flag = 0
    while i < len(word):
        if i+1 <len(word) and not flag and word[i] == pair[0] and word[i+1] == pair[1]:
           
           res.append(merged)
           i+=2
        else:
            res.append(word[i])
            i+=1
    return tuple(res)


vocab = {k: bytes([k]) for k in range(256)}

special_tokens = ["<|endoftext|>"]

for tok in special_tokens:
    vocab[len(vocab)] = tok.encode("utf-8")

# print(len(vocab))

text = "hug hug hug hug hug hugs hugs bug bug bug bug"


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
pre_tokenized = re.finditer(PAT, text)

word_counts = Counter()
for match in pre_tokenized:
    word_bytes = tuple((bytes([x])) for x in match.group().encode("utf-8"))
    # print(word_bytes)
    word_counts[word_bytes] += 1

# print(word_counts) 

# {(b' ', b'h', b'u', b'g'): 4, (b' ', b'b', b'u', b'g'): 4, (b' ', b'h', b'u', b'g', b's'): 2, (b'h', b'u', b'g'): 1}

pair_counts = Counter()

for word, count in word_counts.items():
    for pair in zip(word, word[1:]):
        pair_counts[pair] += count

# test = Counter({(b'a', b'b'): 9, (b'x', b'y'): 3, (b'c', b'd'): 9})

best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))


# print(merge((b'h', b'u', b'g', b's'), (b'u', b'g')))   # (b'h', b'ug', b's')
# print(merge((b'h', b'u', b'g'), (b'u', b'g')))         # (b'h', b'ug')
# print(merge((b'a', b'a', b'a'), (b'a', b'a')))         # (b'aa', b'a')

new_word_counts = Counter()

for word, count in word_counts.items():
    new_word = merge(word, best_pair)
    new_word_counts[new_word] += count
print(new_word_counts)