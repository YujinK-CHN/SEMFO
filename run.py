from mtsoo import *
from cea import cea
from mfea import mfea
from mfeaii import mfeaii
from mfeaii_psesil2 import mfeaii_psesil2
from mfeaii_psesil import mfeaii_psesil
from mfeaii_fsesil import mfeaii_fsesil
from mfeaii_psesil_diff import mfeaii_psesil_diff
from scipy.io import savemat

def callback(res):
  pass

def main():
  config = load_config()
  functions1 = NI_MS().functions
  functions2 = CI_LS().functions
  functions3 = CI_MS().functions
  functions = functions1 + functions2 + functions3
  print(functions)

  for exp_id in range(config['repeat']):
    ''''''
    print('[+] EA - %d/%d' % (exp_id, config['repeat']))
    cea(functions, config, callback)
  
    print('[+] MFEA - %d/%d' % (exp_id, config['repeat']))
    mfea(functions, config, callback)

    print('[+] MFEAII - %d/%d' % (exp_id, config['repeat']))
    mfeaii(functions, config, callback)
    
    print('[+] MFEAII-FSESiL - %d/%d' % (exp_id, config['repeat']))
    mfeaii_fsesil(functions, config, callback)
    
    print('[+] MFEAII-PSESiL2 - %d/%d' % (exp_id, config['repeat']))
    mfeaii_psesil2(functions, config, callback)
    
    print('[+] MFEAII-PSESiL - %d/%d' % (exp_id, config['repeat']))
    mfeaii_psesil(functions, config, callback)

    print('[+] MFEAII-PSESiL-diff - %d/%d' % (exp_id, config['repeat']))
    mfeaii_psesil_diff(functions, config, callback)
    ''''''

if __name__ == '__main__':
  main()
