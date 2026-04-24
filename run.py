from mtsoo import *
from cea import cea
from mfea import mfea
from mfeaii import mfeaii
from mfeaii_fsesil import mfeaii_fsesil
from semfo import semfo
from scipy.io import savemat

def callback(res):
  pass

def main():
  config = load_config()
  func1 = NI_MS().functions
  func2 = CI_LS().functions
  func3 = CI_MS().functions
  func4 = CI_HS().functions
  func5 = NI_HS().functions
  func_low_similarity = func3 + func2 + func1
  func_high_similarity = func4 + func5

  for exp_id in range(config['repeat']):
    ''''''
    print('[+] EA - %d/%d' % (exp_id, config['repeat']))
    cea(func_low_similarity, config, callback)
  
    print('[+] MFEA - %d/%d' % (exp_id, config['repeat']))
    mfea(func_low_similarity, config, callback)
    
    print('[+] MFEAII - %d/%d' % (exp_id, config['repeat']))
    mfeaii(func_low_similarity, config, callback)
    
    '''
    print('[+] MFEAII-FSESiL - %d/%d' % (exp_id, config['repeat']))
    mfeaii_fsesil(func_low_similarity, config, callback)
    '''
    print('[+] SEMFO - %d/%d' % (exp_id, config['repeat']))
    semfo(func_low_similarity, config, callback)
    

if __name__ == '__main__':
  main()
