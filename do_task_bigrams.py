import os
from shorthands import model_names
from tqdm import tqdm
import torch
import jsonlines, json
from transformers import pipeline, AutoTokenizer
from copy import deepcopy


Tasks = {'DYK':{
            'template': [
                {"role": "system", "content": "You are a helpful chatbot assistant that explains what a phrase means."},
                {"role": "user", "content": f'Today I heard about <quote>%TOKENPLACEHOLDER%<quote>. Do you know what this means?'},
            ],
            'tokens': 40

        },
         'Definition':{
            'template': [
                 {"role": "system", "content": "You are a helpful chatbot assistant that explains what a phrase means, replying with identical responses to identical questions for reliability\nUser: What does 'edslfkj' mean\nAssistant: 'edslfkj' has no specific meaning I am aware of."},
                 {"role": "user", "content": f'What does <quote>%TOKENPLACEHOLDER%<quote> mean?'}
                 ],
            'tokens': 40
         },
         'Repeat':{
             'template': [
                 {"role": "system", "content": "You are a helpful chatbot assistant that repeats phrases verbatim when asked."},
                 {"role": "user", "content": f'Repeat this phrase exactly: <quote>%TOKENPLACEHOLDER%<quote>'}
                 ],
            'tokens': 40

         },
         'PythonList': {
            'template': [
                {"role": "system", "content": "You are a helpful chatbot assistant that helps with python related questions."},
                {"role": "user", "content": "I am trying to learn python. What is the output of this? Print the output only with no further explanation.\nUsernames = [<quote>LiquidBoxi胖胖<quote>, <quote>%TOKENPLACEHOLDER%<quote>, <quote>ɹǝʞɹɐd<quote>, <quote>Jhocam(҂ `з´ )<quote>, <quote>AR皮球<quote>]\nprint(Usernames[0:2])"},
                ],
            'tokens': 20
            }

         }

def generate_answers_for_bigrams(m_name, Tasks, bigrams, is_comp=False):
    model_name = model_names[m_name]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = pipeline("text-generation", model=model_name, tokenizer=tok,device_map="auto", torch_dtype=torch.float16,trust_remote_code=True)
    
    for bigram in tqdm(bigrams):
        for task in Tasks:
            task_info = Tasks[task]
            template = deepcopy(task_info['template'])
            template[1]['content'] = template[1]['content'].replace("%TOKENPLACEHOLDER%", bigram['decoded'])
            template[1]['content'] = template[1]['content'].replace("<quote>", bigram['quote_string'])

            tokens = tok.apply_chat_template(template)

            if bigram['prefix_i'] in tokens and bigram['suffix_i'] in tokens:
                res = model(template, max_new_tokens=task_info['tokens'], do_sample=False)[0]['generated_text']
            else:
                res = "Token not found in template"
            
            bigram[task] = res
        save_path = f'Bigrams/{m_name}_tasks.json'
        if is_comp:
            save_path = f'Bigrams/{m_name}_comp_tasks.json'
        with open(save_path, 'w') as f:
            json.dump(bigrams, f, indent=2, ensure_ascii=False)
    del model


def do_tasks_on_improbable_bigrams():
    for name in model_names:
        if os.path.exists(f'Bigrams/{name}_tasks.json'):
            continue
        with jsonlines.open(os.path.join("Bigrams", name+'_bigrams.json')) as f:
            bigrams = [a for a in f]

        improbable_bigrams = [a for a in bigrams if a['multiscript'] and a['quote_string']]
        generate_answers_for_bigrams(name, Tasks, improbable_bigrams[:100])

def do_tasks_on_comparable_bigrams():
    for name in model_names:
        if os.path.exists(f'Bigrams/{name}_comp_tasks.json'):
            continue
        with jsonlines.open(os.path.join("Bigrams", name+'_comp_bigrams.json')) as f:
            comp_bigrams = [a for a in f]

        generate_answers_for_bigrams(name, Tasks, comp_bigrams, True)



if __name__ == '__main__':
    # do_tasks_on_improbable_bigrams()
    do_tasks_on_comparable_bigrams()
