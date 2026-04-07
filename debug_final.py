import sys
import os

print("Script started!")
sys.stdout.flush()

try:
    import pandas as pd
    print("pandas imported")
    sys.stdout.flush()
    import numpy as np
    print("numpy imported")
    sys.stdout.flush()
    from matminer.featurizers.composition import ElementProperty
    print("ElementProperty imported")
    sys.stdout.flush()
    from pymatgen.core import Composition
    print("Composition imported")
    sys.stdout.flush()
except Exception as e:
    print(f"Import failed: {e}")
    sys.stdout.flush()

def main():
    print("Main called")
    sys.stdout.flush()
    # Let's test just the loading part
    files = ['train.xlsx', 'test.xlsx', 'all.xlsx']
    for f in files:
        if os.path.exists(f):
            print(f"Found {f}")
        else:
            print(f"Missing {f}")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
