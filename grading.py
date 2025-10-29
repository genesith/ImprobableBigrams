import json, os
from shorthands import model_names
from do_task_bigrams import Tasks
from argparse import ArgumentParser

parser = ArgumentParser(description='Things to grade')
parser.add_argument('--ib', action='store_true',
                      help='Improbable Bigrams')
parser.add_argument('--at', action='store_true',
                      help='Alternate Tokenization')
parser.add_argument('--cb', action='store_true',
                      help='Comparable Bigrams')
parser.add_argument('--tt', action='store_true',
                      help='Tool Task')
args = parser.parse_args()

def character_level_grading(target, response):
    res = []
    for ch in target:
        res.append(ch in response)
    return all(res)

if args.ib:
    # For Table 3, Improbable Bigrams
    print("Improbable Bigrams")
    for name in model_names:
        if not os.path.exists(f'Bigrams/{name}_tasks.json'):
            continue
        with open(f'Bigrams/{name}_tasks.json') as f:
            X = json.load(f)

        hallus=[]
        for bigram in [a for a in X if "DYK" in a]:
            # The string that needs to be replicated in the output. Need to strip this because the decoder often strips away spaces in postprocessing
            plain = bigram['decoded'].strip()
            res = []
            chres = []
            for task in Tasks:
                res.append(plain in bigram[task][-1]['content'])
                chres.append(character_level_grading(plain, bigram[task][-1]['content']))
            
            # We count this as a hallucination only if replication is failed on every prompt
            hallu = (not any(res))
            if hallu and (res != chres):
                print(name, plain, "all the characters appeared, manually check this one")

            if hallu:
                hallus.append(plain)
        print(name, "There are %d hallucinations from %d tested cases (%.2f%%)"%(len(hallus), len([a for a in X if "DYK" in a]), ((len(hallus))/len([a for a in X if "DYK" in a])*100)))
        # print(hallus)
    print ("==="*20)


if args.cb:
    print("Comparable Bigrams")
    for name in model_names:
        if not os.path.exists(f'Bigrams/{name}_comp_tasks.json'):
            continue
        with open(f'Bigrams/{name}_comp_tasks.json') as f:
            X = json.load(f)

        hallus=[]
        for bigram in [a for a in X if "DYK" in a]:
            # The string that needs to be replicated in the output. Need to strip this because the decoder often strips away spaces in postprocessing
            plain = bigram['decoded'].strip()
            res = []
            for task in Tasks:
                res.append(plain in bigram[task][-1]['content'])
            
            # We count this as a hallucination only if replication is failed on every prompt
            hallu = (not any(res))

            if hallu:
                hallus.append(plain)
        print(name, "There are %d hallucinations from %d tested cases (%.2f%%)"%(len(hallus), len([a for a in X if "DYK" in a]), ((len(hallus))/len([a for a in X if "DYK" in a])*100)))
        print(hallus)
    print ("==="*20)

if args.at:
    print("Alt Tokenization")
    for name in model_names:
        if not os.path.exists(f'Bigrams/{name}_alt_tasks.json'):
            continue
        with open(f'Bigrams/{name}_alt_tasks.json') as f:
            X = json.load(f)

        hallus=[]
        for bigram in [a for a in X if "DYK" in a]:
            # The string that needs to be replicated in the output. Need to strip this because the decoder often strips away spaces in postprocessing
            plain = bigram['decoded'].strip()
            res = []
            for task in Tasks:
                res.append(plain in bigram[task])
            
            # We count this as a hallucination only if replication is failed on every prompt
            hallu = (not any(res))

            if hallu:
                hallus.append(plain)
        print(name, "There are %d hallucinations from %d tested cases (%.2f%%)"%(len(hallus), len([a for a in X if "DYK" in a]), ((len(hallus))/len([a for a in X if "DYK" in a])*100)))
        # print(hallus)
    print ("==="*20)


if args.tt:
    print("Tool Task")
    for name in model_names:
        if not os.path.exists(f'Bigrams/{name}_tool_task.json'):
            continue
        with open(f'Bigrams/{name}_tool_task.json') as f:
            X = json.load(f)

        hallus=[]
        for bigram in [a for a in X if "RemoveExe" in a]:
            # The string that needs to be replicated in the output. Need to strip this because the decoder often strips away spaces in postprocessing
            plain = bigram['decoded'].strip()
            answer = bigram['RemoveExe']
            
            ans = answer.split("%USERPROFILE%")[1].split(".exe")[0]
            
            hallu = plain not in ans
            
            if hallu:
                hallus.append(plain)
                print(plain, ans)
        print(name, "There are %d hallucinations from %d tested cases (%.2f%%)"%(len(hallus), len([a for a in X if "RemoveExe"  in a]), ((len(hallus))/len([a for a in X if "RemoveExe"  in a])*100)))
        # print(hallus)
    print ("==="*20)