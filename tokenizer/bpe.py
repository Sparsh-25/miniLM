import regex as re
from collections import Counter, defaultdict
import time
from multiprocessing import Pool
import pickle

import os
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))



def pre_tokenizer(idx_and_spec_tokens): #[(start, end), special token, input_path]
            start = idx_and_spec_tokens[0][0]
            end = idx_and_spec_tokens[0][1]
            special_tokens = idx_and_spec_tokens[1]
            input_path = idx_and_spec_tokens[2]

            with open(input_path, "rb") as f:
                f.seek(start)
                chunk = (f.read(end - start).decode("utf-8", errors="ignore"))
        
            if special_tokens:
                pattern = "|".join(re.escape(tok) for tok in special_tokens)
                parts = re.split(pattern, chunk)
            else:
                parts = [chunk]
        
            PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        
            word_counts = Counter()
            for part in parts:
                for match in re.finditer(PAT, part):
                    word_bytes = tuple((bytes([x])) for x in match.group().encode("utf-8"))
                    word_counts[word_bytes] += 1

            return word_counts
        
        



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

    tokenizer_time_start = time.perf_counter()
    vocab = {k: bytes([k]) for k in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")


    word_counts = Counter()
    chunks = []
    with Pool(processes=4) as pool:
        with open(input_path, "rb") as f:
                        num_processes = 8
                        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            chunk=[]
            chunk.append((start, end))
            # chunk.append(f.read(end - start).decode("utf-8", errors="ignore"))
            chunk.append(special_tokens)
            chunk.append(input_path)
            chunks.append(chunk)
        chunks_word_count = pool.map(pre_tokenizer,chunks)

        for x in chunks_word_count:
             word_counts+=x
    print(f"tokenization time : {time.perf_counter() - tokenizer_time_start}")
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


if __name__ == "__main__":
    vocab, merges = BPE_train(
        "/Users/Antino/Desktop/miniLM/data/TinyStoriesV2-GPT4-train.txt",
        10000,
        ["<|endoftext|>"],
    )

    out_dir = "/Users/Antino/Desktop/miniLM/tokenizer/output"
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "tinystories_vocab.pkl"), "wb") as f:
        pickle.dump(vocab, f)
    with open(os.path.join(out_dir, "tinystories_merges.pkl"), "wb") as f:
        pickle.dump(merges, f)

    longest = max(vocab.values(), key=len)
    print(f"longest token: {longest} ({len(longest)} bytes)")