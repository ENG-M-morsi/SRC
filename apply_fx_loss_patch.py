# apply_fx_loss_patch.py - lets --loss use FFT and KD (from loss/fx_losses.py).
# Adds 3 lines to loss/__init__.py, nothing else. Keeps loss/__init__.py.bak.
# Usage (from the src folder, once):   python apply_fx_loss_patch.py
import re
import shutil
import sys
from pathlib import Path

p = Path('loss/__init__.py')
if not Path('loss/fx_losses.py').exists():
    sys.exit('loss/fx_losses.py is missing - copy it into src/loss/ first.')
raw = p.read_bytes().decode('utf-8')
crlf = '\r\n' in raw
txt = raw.replace('\r\n', '\n')
if "fx_losses" in txt:
    sys.exit('loss/__init__.py is already patched - nothing to do.')

m = re.search(r"^([ \t]*)elif loss_type\.find\('VGG'\) >= 0:", txt, flags=re.M)
if not m:
    sys.exit("Could not find the line  elif loss_type.find('VGG') >= 0:  in loss/__init__.py.\n"
             "Add these lines by hand, just before the VGG branch, same indentation:\n"
             "    elif loss_type in ('FFT', 'KD'):\n"
             "        loss_function = getattr(import_module('loss.fx_losses'), loss_type)(args)")
ind = m.group(1)
step = '    ' if '\t' not in ind else '\t'
new = (ind + "elif loss_type in ('FFT', 'KD'):\n" +
       ind + step + "loss_function = getattr(import_module('loss.fx_losses'), loss_type)(args)\n")
txt = txt[:m.start()] + new + txt[m.start():]
if 'from importlib import import_module' not in txt:
    txt = 'from importlib import import_module\n' + txt
shutil.copy(p, str(p) + '.bak')
p.write_bytes((txt.replace('\n', '\r\n') if crlf else txt).encode('utf-8'))
print('loss/__init__.py patched (backup: loss/__init__.py.bak). You can now use e.g. --loss 1*L1+0.05*FFT')
