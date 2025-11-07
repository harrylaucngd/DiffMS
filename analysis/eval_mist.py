import numpy as np

import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from tqdm import tqdm

FP_PATH = "./canopus_fps.csv"
INCHI_PATH = "./canopus_inchis.txt"
FPSIZE = 4096
THRESHOLD = 0.5


def main():
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=FPSIZE)
    
    fps = np.loadtxt(FP_PATH, delimiter=',')
    assert len(fps.shape) == 2 and fps.shape[1] == FPSIZE, (
            f"fingerprint size does not match: {fps.shape[1]} but expected {FPSIZE = }")
    
    with open(INCHI_PATH, "r") as f:
        inchis = f.readlines()
    assert fps.shape[0] == len(inchis), (
            f"number of fingerprints does not match: fps = {fps.shape[0]} but inchis = {len(inchis)}")

    all_sim = []
    false_pos = []
    false_neg = []
    
    print(f"Analysing MIST output with threshold of {THRESHOLD}")
    
    for idx, inchi in enumerate(tqdm(inchis)):
        mol = Chem.MolFromInchi(inchi)
        true_fp = mfpgen.GetFingerprint(mol)
        true_ones = set(list(true_fp.GetOnBits()))
        
        pred_fp = DataStructs.ExplicitBitVect(FPSIZE)
        pred_ones = set(np.nonzero(fps[idx] >= THRESHOLD)[0].tolist())
        pred_fp.SetBitsFromList(sorted(pred_ones))
        
        sim = DataStructs.TanimotoSimilarity(true_fp, pred_fp)
        all_sim.append(sim)
        
        false_pos.append(len(pred_ones.difference(true_ones)))
        false_neg.append(len(true_ones.difference(pred_ones)))
        
    all_sim = np.asarray(all_sim)
    false_pos = np.asarray(false_pos)
    false_neg = np.asarray(false_neg)
    
    hist_sim, bins_sim = np.histogram(all_sim, bins=20, range=(0,1))
    hist_pos, _ = np.histogram(false_pos, bins=11, range=(0,10))
    hist_neg, _ = np.histogram(false_neg, bins=11, range=(0,10))
    
    with np.printoptions(formatter={'all': lambda x: f"{int(x):4d}"}):
        print(f"Tanimoto Similarity -\n\tMean\t{all_sim.mean()}\n\tHist\t{hist_sim}\n\tBins\t{np.arange(0,100,5)}")
        print(f"False positive (bits) -\n\tMean\t{false_pos.mean()}\n\tHist\t{hist_pos}\n\tBins\t{np.arange(11)}")
        print(f"False negative (bits) -\n\tMean\t{false_neg.mean()}\n\tHist\t{hist_neg}\n\tBins\t{np.arange(11)}")

if __name__ == "__main__":
    main()
