from mtsoo import *
from cea import cea
from mfea import mfea
from mfeaii import mfeaii
from mfeaii_fullsesil import mfeaii_fullsesil
from mfeaii_psesil import mfeaii_psesil
from mfeaii_psesil_diff import mfeaii_psesil_diff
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
    '''
    print('[+] EA - %d/%d' % (exp_id, config['repeat']))
    cea(functions, config, callback)
  
    print('[+] MFEA - %d/%d' % (exp_id, config['repeat']))
    mfea(functions, config, callback)

    print('[+] MFEAII - %d/%d' % (exp_id, config['repeat']))
    mfeaii(functions, config, callback)
    '''
    print('[+] MFEAII-SESiL - %d/%d' % (exp_id, config['repeat']))
    mfeaii_fullsesil(functions, config, callback)
    '''
    print('[+] MFEA-PSESiL - %d/%d' % (exp_id, config['repeat']))
    mfeaii_psesil(functions, config, callback)

    print('[+] MFEA-PSESiL-diff - %d/%d' % (exp_id, config['repeat']))
    mfeaii_psesil_diff(functions, config, callback)
    '''

if __name__ == '__main__':
  main()
