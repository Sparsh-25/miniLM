import regex as re
from collections import Counter, defaultdict
import time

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
    time_pretokenization_start = time.perf_counter()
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
            word_counts[word_bytes] += 1
    print(f"pre tokenization time : {time.perf_counter()-time_pretokenization_start}")


    merges = []

    pair_counts = Counter()
    pair_to_words = defaultdict(set)
    
    for word, count in word_counts.items():
        for pair in zip(word, word[1:]):
            pair_counts[pair] += count
            pair_to_words[pair].add(word)


    merging_time_start = time.perf_counter()
    while len(vocab) < vocab_size:

        if not pair_counts:
            break

        best_pair= max(pair_counts, key= lambda pair: (pair_counts[pair], pair))
            



        for w in list(pair_to_words[best_pair]):
            new_word = merge(w, best_pair)
            if new_word != w:
                count = word_counts[w]
                for pair in zip(w, w[1:]):
                    pair_counts[pair] -= count
                    if w in pair_to_words[pair]:
                        pair_to_words[pair].remove(w)
                for pair in zip(new_word, new_word[1:]): 
                    pair_counts[pair] += count
                    pair_to_words[pair].add(new_word)
                    
                del word_counts[w]
                word_counts[new_word] += count
                


        
        merges.append(best_pair)

        vocab[len(vocab)] = best_pair[0]+best_pair[1]
    print(f"merging time: {time.perf_counter() - merging_time_start}")
    return vocab, merges

vocab, merges = BPE_train("/Users/Antino/Desktop/miniLM/data/TinyStoriesV2-GPT4-valid.txt",500, ["<|endoftext|>"])
