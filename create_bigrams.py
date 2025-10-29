from transformers import AutoTokenizer
import jsonlines
import os
from shorthands import model_names, report_names
from bpe_utils import unic2byte, byte2unic, UNIC_TYPES, evaluate_structure
import unicodeblock.blocks
from tqdm import tqdm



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
    

def generate_all_frag_bigrams(token_reports, tok, threshold =0.5):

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
    token_reports = sorted(token_reports,key=lambda x: x['main_metric'])

    # Some general filters on tokens

    # 1. We are keeping only the top half of trained tokens.
    above_thresh_percentile = token_reports[int(len(token_reports)*threshold):]
    # 2. We discard tokens that contain text control characters.
    above_thresh_percentile = [a for a in above_thresh_percentile if not check_for_inapporpriate_chars(a['decoded'])]
    # 3. We discard single-character tokens
    above_thresh_percentile = [a for a in above_thresh_percentile if a['category']=='UNDECODEABLE' and len(a['raw_vocab'])>1]

    Sorted_By_Structure = {}
    for report in above_thresh_percentile:
        structure = evaluate_structure(report['raw_vocab'])
        if structure not in Sorted_By_Structure:
            Sorted_By_Structure[structure] = []
        Sorted_By_Structure[structure].append(report)

    for k in Sorted_By_Structure:
        print(k, len(Sorted_By_Structure[k]))

    successes = []
    # combine prefixes and matching suffixes based on their structure
    for prefix_key in Sorted_By_Structure:
        
        # prefix keys are ones starting with 0
        if prefix_key[0] != "0":
            continue

        suffix_cands = []
        
        # match with the reverse key
        if prefix_key[::-1] in Sorted_By_Structure:
            suffix_cands.extend(Sorted_By_Structure[prefix_key[::-1]])
        
        # prefixes can also be matched with continuous continuation byte sequences

        if "%s,-%s"%(prefix_key.split(",")[1],prefix_key.split(",")[1]) in Sorted_By_Structure:
            suffix_cands.extend(Sorted_By_Structure["%s,-%s"%(prefix_key.split(",")[1],prefix_key.split(",")[1])])


        for prefix in tqdm(Sorted_By_Structure[prefix_key]):
            successes.extend(try_prefix_suffixes(tok, prefix, suffix_cands))

    successes = sorted(successes,key=lambda x: x['total_score'])
    return successes


report_dir = "GlitchReports"
bigrams_dir = "Bigrams"
# for name in model_names:
#     print(name)
#     rep_name = report_names[name]
#     model_name = model_names[name]
#     with jsonlines.open(os.path.join(report_dir, rep_name)) as f:
#         tok_reports = [a for a in f]
#     tok = AutoTokenizer.from_pretrained(model_name)
#     succs = generate_all_frag_bigrams(tok_reports, tok)
#     with jsonlines.open(os.path.join(bigrams_dir, name+'_bigrams.json'),'w') as f:
#         f.write_all(succs)
#     print("Total of %d bigrams"%(len(succs)))

for name in ['nemo']:
    print(name)
    rep_name = report_names[name]
    model_name = model_names[name]
    with jsonlines.open(os.path.join(report_dir, rep_name)) as f:
        tok_reports = [a for a in f]
    tok = AutoTokenizer.from_pretrained(model_name)
    succs = generate_all_frag_bigrams(tok_reports, tok,0)
    with jsonlines.open(os.path.join(bigrams_dir, name+'_bigramsFULL.json'),'w') as f:
        f.write_all(succs)
    print("Total of %d bigrams"%(len(succs)))