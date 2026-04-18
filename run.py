from mtsoo import *
from cea import cea
from mfea import mfea
from mfeaii import mfeaii
from mfeaiii import mfeaiii
from mfeaiv import mfeaiv
from mfeav import mfeav
from scipy.io import savemat

def callback(res):
  pass

def main():
  config = load_config()
  functions1 = NI_MS().functions
  functions2 = CI_LS().functions
  functions = functions1 + functions2
  print(functions)

  for exp_id in range(config['repeat']):
    ''''''
    print('[+] EA - %d/%d' % (exp_id, config['repeat']))
    cea(functions, config, callback)
  
    print('[+] MFEA - %d/%d' % (exp_id, config['repeat']))
    mfea(functions, config, callback)
    
    print('[+] MFEAII - %d/%d' % (exp_id, config['repeat']))
    mfeaii(functions, config, callback)
    
    print('[+] MFEAIV - %d/%d' % (exp_id, config['repeat']))
    mfeaiv(functions, config, callback)

    print('[+] MFEAV - %d/%d' % (exp_id, config['repeat']))
    mfeav(functions, config, callback)
    ''''''

if __name__ == '__main__':
  main()
