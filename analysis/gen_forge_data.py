import re

import numpy as np
import rdkit.Chem as Chem
from tqdm import tqdm

smiles_regex = re.compile("(\[[^\]]+]|Br?|Cl?|Si?|N|O|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")

DATASET = "canopus"
INPUT_INCHI_PATH = f"./{DATASET}_inchis.txt"
INPUT_FP_PATH = f"./{DATASET}_fps.csv"
# INPUT_FP_PATH = f"./{DATASET}_test_perbit.csv"
THRESHOLD = 0.5
OUTPUT_TEST_PATH = f"./mist.{DATASET}.thresh{THRESHOLD}.morgan4096.smiles.test"
# OUTPUT_TEST_PATH = f"./mist.{DATASET}.threshper.morgan4096.smiles.test"


def main():
    fps = np.loadtxt(INPUT_FP_PATH, delimiter=',')
    inchis = []
    names = []
    with open(INPUT_INCHI_PATH, 'r') as f:
        for line in f:
            # name, inchi = line.split("\t")
            # names.append(name.strip())
            inchi = line
            inchis.append(inchi.strip())
    
    total, invalid = 0, 0
    output_file = open(OUTPUT_TEST_PATH, "w")
    for idx, inchi in enumerate(tqdm(inchis)):
        m = Chem.MolFromInchi(inchi)
        if m is None:
            invalid += 1
            continue

        # Smiles (tokenized)
        smi = Chem.MolToSmiles(m)
        tokens = [token for token in smiles_regex.findall(smi)]
        # assert smi == ''.join(tokens), print(smi)
        smi_tokenized = ' '.join(tokens)
        
        # fp
        on_bits = set(np.nonzero(fps[idx] >= THRESHOLD)[0].tolist())
        on_bits_str = " ".join([str(x) for x in on_bits])
        
        # write line
        output_file.write(f"{smi_tokenized}\t{on_bits_str}\n")
        total += 1
    
    output_file.close()
    print(f"Generation done.\nTotal number: {total}\nNumber of invalid Inchi: {invalid}")


if __name__ == "__main__":
    main()