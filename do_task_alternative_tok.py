import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from do_task_bigrams import Tasks
import os
import json, jsonlines
from shorthands import model_names
from tqdm import tqdm
from copy import deepcopy



def replace_sublist_all(tokens, old_sublist, new_sublist):
    """
    Replace *all* occurrences of old_sublist in tokens with new_sublist.
    Returns the modified tokens.
    """
    i = 0
    while i <= len(tokens) - 2:
        # Check if current slice matches old_sublist
        if tokens[i : i + 2] == old_sublist:
            # Splice out the old sublist and insert the new
            tokens = tokens[:i] + new_sublist + tokens[i + 2:]
            # Advance i by length of the inserted sublist 
            # so we don't immediately recheck inside the newly inserted part
            i += len(new_sublist)
        else:
            i += 1
    return tokens


def get_alternative_tokenization(bigram, tok):
    newchar = bigram['decoded']
    left = bigram['prefix'].replace("�","")
    if left !="":
        newchar = newchar.split(left)[1]
    right = bigram['suffix'].replace("�","")
    if right !="":
        newchar = newchar.split(right)[0]
    if len(newchar)!= 1:
        print(name, newchar, bigram['decoded'])
        assert False
    alt_tokenization = []
    for part in [left, newchar, right]:
        alt_tokenization.extend(tok.encode(part, add_special_tokens=False))
    return alt_tokenization



def generate_alt_answers_for_bigrams(m_name, Tasks, bigrams):
    model_name = model_names[m_name]
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    for bigram in tqdm(bigrams):
        alt_tokens = get_alternative_tokenization(bigram, tok)
        for task in Tasks:
            task_info = Tasks[task]
            template = deepcopy(task_info['template'])
            template[1]['content'] = template[1]['content'].replace("%TOKENPLACEHOLDER%", bigram['decoded'])
            template[1]['content'] = template[1]['content'].replace("<quote>", bigram['quote_string'])

            task_tokens = tok.apply_chat_template(template, add_generation_prompt=True)
            
            assert task_tokens.count(bigram['prefix_i']) == 1 and task_tokens.count(bigram['suffix_i']) == 1
            
            alt_task_tokens = replace_sublist_all(task_tokens, [bigram['prefix_i'], bigram['suffix_i']], alt_tokens)

            input_ids = torch.tensor([alt_task_tokens]).to(model.device)

            outputs = model.generate(
                input_ids=input_ids,
                max_new_tokens=task_info['tokens'],
                do_sample=False
            )
            task_length = len(alt_task_tokens)
            bigram[task] = tok.decode(outputs[0][task_length:])

        with open(f'Bigrams/{m_name}_alt_tasks.json', 'w') as f:
            json.dump(bigrams, f, indent=2, ensure_ascii=False)
    del model



if __name__ == '__main__':
    for name in list(model_names.keys())[::-1]:
        if os.path.exists(f'Bigrams/{name}_alt_tasks.json'):
            continue
        with jsonlines.open(os.path.join("Bigrams", name+'_bigrams.json')) as f:
            bigrams = [a for a in f]

        improbable_bigrams = [a for a in bigrams if a['multiscript'] and a['quote_string']]
        generate_alt_answers_for_bigrams(name, Tasks, improbable_bigrams[:100])