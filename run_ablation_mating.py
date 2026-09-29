import sys
sys.path.insert(0, ".")
from mtsoo import *
from semfo_canonical import semfo_canonical

config = load_config()
config['output_dir'] = "paper_figures/ablation_mating/results/semfo_canonical"

func1 = NI_MS().functions
func2 = CI_LS().functions
func3 = CI_MS().functions
func_low_similarity = func3 + func2 + func1

def cb(res):
    pass

for exp_id in range(config['repeat']):
    print(f"[+] SEMFO-canonical - {exp_id+1}/{config['repeat']}")
    semfo_canonical(func_low_similarity, config, cb)
