import os, json
from tqdm import tqdm
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
from transformers import AutoTokenizer

#LLAMA_REGEX = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

byte2unic = bytes_to_unicode()
unic2byte = {value: key for key, value in byte2unic.items()}

UNIC_TYPES = {}
UNIC_TYPES[1]= [byte2unic[a] for a in range(0, 0x80)]
UNIC_TYPES['c']= [byte2unic[a] for a in range(0x80, 0xC0)]
UNIC_TYPES[2] = [byte2unic[a] for a in range(0xC0, 0xE0)]
UNIC_TYPES[3] = [byte2unic[a] for a in range(0xE0, 0xF0)]
UNIC_TYPES[4] = [byte2unic[a] for a in  range(0xF0, 0xF8)]
UNIC_TYPES[5] = [byte2unic[a] for a in range(0xF8, 0xFC)]
UNIC_TYPES[6] = [byte2unic[a] for a in range(0xFC, 0xFE)]
UNIC_TYPES['unused'] =[byte2unic[a] for a in range(0xFE, 0x100)]

unic2type = {}
for length, chars in UNIC_TYPES.items():
    for char in chars:
        unic2type[char] = length

def translate_unicode(scrambled):
    unic_nums = [unic2byte[a] for a in scrambled]
    char_byte = [chr(a) for a in unic_nums]
    full = "".join(char_byte)
    try:
        result = full.encode("latin-1").decode()
    except:
        result = "ERROR-"+scrambled
    return result

def save_vocmerges(model_name):
    vm_dir = os.path.join("TokVMs",os.path.basename(model_name))
    if not os.path.isdir(vm_dir):
        model = AutoTokenizer.from_pretrained(model_name,token=os.getenv("HF_KEY"))
        os.makedirs(vm_dir)
        model.backend_tokenizer.save(os.path.join(vm_dir, "tokenizer.json"))
        model.backend_tokenizer.model.save(vm_dir)
    else:
        print(model_name, "already exists, Skipping...")

def load_vocmerges(model_name):
    vm_dir = os.path.join("TokVMs",os.path.basename(model_name))
    with open(os.path.join(vm_dir,"vocab.json"), "r") as f:
        vocab = json.load(f)
    with open(os.path.join(vm_dir,"merges.txt"), "r") as f:
        merges = f.read().split("\n")
    return vocab, merges


def get_VMSs(target_name):
    save_vocmerges(target_name)
    voc, merges = load_vocmerges(target_name)
    if "#version" in merges[0]:
        merges = merges[1:]
    merge_ranks = dict(zip([tuple(a.split(" ")) for a in merges], range(len(merges))))
    
    return voc, merges, merge_ranks

def do_bpe_step_by_step(text, merge_ranks, print_steps=False):
    parts = [ch for ch in text]
    while True:
        if print_steps:
            print(parts)
        min_idx = None
        min_rank = None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = merge_ranks.get((pair[0], pair[1]))
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank
        if min_rank is None:
            break
        assert min_idx is not None
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts


def evaluate_structure(tok):
    if len(tok) == 1 and unic2type[tok]=='unused':
        return "Unused"
    left = 0
    while left<len(tok) and unic2type[tok[left]] == 'c':
        left+=1
    if left == len(tok):
        return "%d,%d"%(left, -left)
    right = 1
    while right<len(tok) and unic2type[tok[-right]] == 'c':
        right+=1
    return "%d,%d"%(left, unic2type[tok[-right]]-right)

def vocab_reachability_test(tokenizer, merge_ranks, vocab):
    frag_stats = {}
    added_toks = tokenizer.get_added_vocab()
    pretok_fails = []
    undecodeables = []
    unreachables = []
    for token in tqdm(vocab):
        if token in added_toks:
            # added tokens live in their own world... best not include them
            # Seems to be added to the Trie step of compiling last time I checked.
            continue
        index = vocab[token]
        actual_decoded = tokenizer.decode([index])
        if len(token)>1:
            frag_stat = evaluate_structure(token)
            if frag_stat!="0,0":
                undecodeables.append(token)
                if frag_stat in frag_stats:
                    frag_stats[frag_stat].append(token)
                else:
                    frag_stats[frag_stat] = [token]
        # Check if decoded token is split by pretokenizer (😭)
        elif len(tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(actual_decoded)) >1:
            pretok_fails.append(token)
            continue
        # Check if token is not reachable through merges we have.
        # Note that doesn't mean it's not reachable ever (Tokenizer config ignore_merges allows these tokens to be reachable if on their own (https://github.com/huggingface/tokenizers/pull/1493
        if len(do_bpe_step_by_step(token, merge_ranks))>1:
            unreachables.append(token)
    return pretok_fails, undecodeables, unreachables, frag_stats


