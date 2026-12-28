import regex as re
from collections import Counter

def merge(word, pair): # merge_word((b'h', b'u', b'g', b's'), (b'u', b'g'))   # (b'h', b'ug', b's')
    res=[]
    merged = pair[0]+pair[1]
    # print(merged)
    i=0
    while i < len(word):
        if i+1 <len(word) and word[i] == pair[0] and word[i+1] == pair[1]:
           res.append(merged)
           i+=2
        else:
            res.append(word[i])
            i+=1
    return tuple(res)

def BPE_train(input_path, vocab_size, special_tokens):
    with open(input_path, "r",encoding="utf-8") as f:
        text = f.read()

    vocab = {k: bytes([k]) for k in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")
    # print(len(vocab)) # 256 +1 special token
    if special_tokens:
        pattern = "|".join(re.escape(tok) for tok in special_tokens)
        parts = re.split(pattern, text)
    else:
        parts = [text]

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    word_counts = Counter()
    for part in parts:
        for match in re.finditer(PAT, part):
            word_bytes = tuple((bytes([x])) for x in match.group().encode("utf-8"))
            # print(word_bytes) # example (b' ', b'h', b'u', b'g')
            word_counts[word_bytes] += 1
    print(word_counts) #Counter({(b' ', b'h', b'u', b'g'): 4, (b' ', b'b', b'u', b'g'): 4, (b' ', b'h', b'u', b'g', b's'): 2, (b'h', b'u', b'g'): 1})

    # pair_counts = Counter()

    # for word, count in word_counts.items():
    #     for pair in zip(word, word[1:]):
    #         pair_counts[pair] += count

    # test = Counter({(b'a', b'b'): 9, (b'x', b'y'): 3, (b'c', b'd'): 9})

    # best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))

    #Merge Test
    # print(merge((b'h', b'u', b'g', b's'), (b'u', b'g')))   # (b'h', b'ug', b's')
    # print(merge((b'h', b'u', b'g'), (b'u', b'g')))         # (b'h', b'ug')
    # print(merge((b'a', b'a', b'a'), (b'a', b'a')))         # (b'aa', b'a')



    merges = []

    while len(vocab) < vocab_size:

        pair_counts = Counter()

        for word, count in word_counts.items():
            for pair in zip(word, word[1:]):
                pair_counts[pair] += count

        if not pair_counts:
            break

        best_pair= max(pair_counts, key= lambda pair: (pair_counts[pair], pair))
        new_word_counts = Counter()

        for word, count in word_counts.items():
            new_word = merge(word, best_pair)
            new_word_counts[new_word] += count

        word_counts = new_word_counts
        
        merges.append(best_pair)

        vocab[len(vocab)] = best_pair[0]+best_pair[1]

    return vocab, merges

vocab, merges = BPE_train("/Users/Antino/Desktop/miniLM/tokenizer/test.txt", 261, ["<|endoftext|>"])
print(merges)