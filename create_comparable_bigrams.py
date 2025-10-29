from transformers import AutoTokenizer
import jsonlines
import os
from shorthands import model_names, report_names
from bpe_utils import unic2byte, byte2unic, UNIC_TYPES, evaluate_structure
import unicodeblock.blocks
from tqdm import tqdm
import json


def check_for_inapporpriate_chars(word):
    return any(char in word for char in ["\r", "\t", "\n", '"', "'"])

def try_prefix_suffixes(tok, prefix_report, suffixes_report):
    
    prefix = prefix_report['i']
    successes = []
    for suffix_report in suffixes_report:
        suffix = suffix_report['i']
        decoded = tok.decode([prefix, suffix])
        
        # Tests if the bigram gets tokenized into its intended components.
        reencoded = tok.encode(decoded)
        if not (prefix in reencoded and suffix in reencoded):
            continue
        
        # Also it needs to work well with quotations, since it will be used for programmtic testing.
        quote_string = False

        single_quoted = " '"+decoded+"',"
        reencoded_single = tok.encode(single_quoted)
        if prefix in reencoded_single and suffix in reencoded_single:
            quote_string = "'"
        
        double_quoted = ' "'+decoded+'",'
        reencoded_double = tok.encode(double_quoted)
        if prefix in reencoded_double and suffix in reencoded_double:
            quote_string = '"'
        
        # Check for multiple scripts
        uniblocks = set()
        for char in decoded:
            block =unicodeblock.blocks.of(char)
            if block not in ['SPACE','BASIC_PUNCTUATION']:
                uniblocks.add(block)
        is_multiscript =  len(uniblocks) > 1
        successes.append({'decoded': decoded, 'prefix':tok.decode(prefix), 'suffix': tok.decode(suffix), 'prefix_i': prefix, 'suffix_i': suffix, 'multiscript': is_multiscript, 'prefix_score': prefix_report['main_metric'], 'suffix_score': suffix_report['main_metric'], 'total_score': prefix_report['main_metric']+suffix_report['main_metric'], 'quote_string': quote_string})

    return successes


def find_previous_valid(lst, target_index, check_dict, num_results):
    valid_indices = []
    
    # Work backwards from target_index
    for i in range(target_index - 1, -1, -1):
        if check_dict(lst[i]):
            valid_indices.append(lst[i])
            if len(valid_indices) == num_results:
                break
                
    return valid_indices

def generate_comp_bigrams(token_reports, tok, bigrams):

    # For consistency, we use Embedding L2 norm as metric for models without tied embeddings
    if 'E_{in} L2 Norm' in token_reports[0]['indicator_names']:
        indicator_ind = token_reports[0]['indicator_names'].index("E_{in} L2 Norm")
    else:
        # For models with tied embeddings, we use E_{out} Cosine Distance
        print("No E_{in} L2 Norm found, so E_{out}L2 is used. Double check if this model uses tied embeddings.")
        print(token_reports[0])
        indicator_ind = token_reports[0]['indicator_names'].index("E_{out} Cosine Distance")
    for rep in token_reports:
        rep['main_metric'] = rep['indicators'][indicator_ind]
    sorted_reports = sorted(token_reports,key=lambda x: x['main_metric'])

    # For each bigram, we want to find a comparable bigram
    comparable_bigrams = []
    for bigram in bigrams:
        prefix_i = bigram['prefix_i']
        prefix_loc = next((i for i, d in enumerate(sorted_reports) if d.get('i') == prefix_i), -1)
        suffix_i = bigram['suffix_i']
        suffix_loc = next((i for i, d in enumerate(sorted_reports) if d.get('i') == suffix_i), -1)

        # Find one comparable bigram in a window of 5 neighbor complete tokens. Increase up to 25 before giving up.
        tries = 0
        found = False
        while tries < 5 and not found:
            pref_cands = find_previous_valid(sorted_reports, prefix_loc, lambda x: x['category']=="OK", 5+5*tries)
            suff_cands = find_previous_valid(sorted_reports, suffix_loc, lambda x: x['category']=="OK", 5+5*tries)
            for pref_cand in pref_cands:
                succs = [a for a in try_prefix_suffixes(tok, pref_cand, suff_cands) if a['quote_string']]
                if succs !=[]:
                    found = True
                    break
            if found:
                break
            tries +=1
        if succs==[]:
            raise Exception("Failed to find", len(comparable_bigrams))
        
        comparable_bigrams.append(succs[0])

    return comparable_bigrams
    


report_dir = "GlitchReports"
bigrams_dir = "Bigrams"
for name in model_names:
    if os.path.exists(os.path.join(bigrams_dir, name+'_comp_bigrams.json')):
        continue
    print(name)
    rep_name = report_names[name]
    model_name = model_names[name]
    with jsonlines.open(os.path.join(report_dir, rep_name)) as f:
        tok_reports = [a for a in f]
    tok = AutoTokenizer.from_pretrained(model_name)

    with open(os.path.join(bigrams_dir, name+"_tasks.json")) as f:
        bigrams = json.load(f)

    comparables = generate_comp_bigrams(tok_reports, tok, bigrams)
    with jsonlines.open(os.path.join(bigrams_dir, name+'_comp_bigrams.json'),'w') as f:
        f.write_all(comparables)
