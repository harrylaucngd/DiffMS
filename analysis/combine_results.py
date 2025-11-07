import pandas as pd
import numpy as np

from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


DATASET = "canopus"
THRESHOLD = "per" #0.5  # "per"
INCHI_FILE = f"./{DATASET}_inchis.txt"
FPS_FILE = f"./{DATASET}_fps.csv"
MOLFORGE_FILE = f"./mist.{DATASET}.thresh{THRESHOLD}.out"
OUT_FILE = f"./combined.{DATASET}.thresh{THRESHOLD}.pkl"

mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096)


with open(INCHI_FILE, 'r') as f:
    list_of_inchis = [x.strip() for x in f.readlines()]

fps = np.loadtxt(FPS_FILE, delimiter=',')

true_fps = []
for inchi in list_of_inchis:
    mol = Chem.MolFromInchi(inchi)
    assert mol is not None, f"Invalid inchi: {inchi}"
    true_fps.append(mfpgen.GetFingerprintAsNumPy(mol))
true_fps = np.vstack(true_fps)

mf_df = pd.read_csv(MOLFORGE_FILE, delimiter="\t", names=["true_inchi", "structure_match", "top1_tani", "top10_tani"] + [f"inchi_{x}" for x in range(10)])

mf_df["source_inchi"] = list_of_inchis
mf_df["mist_fps"] = [fp for fp in fps]
mf_df["true_fps"] = [fp for fp in true_fps]

# print(mf_df.head(5))
# print(mf_df.columns)
# print(mf_df.shape)

if not mf_df["source_inchi"].equals(mf_df["true_inchi"]):
    print("Ordering of inchis is not correct, checking")
    invalid = 0
    for i in range(len(mf_df)):
        if mf_df["source_inchi"][i] != mf_df["true_inchi"][i]:
            print(i)
            print(f"\tMIST inchi: {mf_df['source_inchi'][i]}\n\tMolForge inchi: {mf_df['true_inchi'][i]}")
            print(f"\tPrevious inchi: {mf_df['source_inchi'][i-1]}")
            invalid += 1

            # Fix by setting to null
            if mf_df['source_inchi'][i-1] == mf_df['true_inchi'][i]:
                mf_df.loc[i, "true_inchi"] = mf_df["source_inchi"].iloc[i]
                mf_df.loc[i, "structure_match"] = False
                mf_df.loc[i, "top1_tani"] = 0
                mf_df.loc[i, "top10_tani"] = 0
                for x in range(10):
                    mf_df.loc[i, f"inchi_{x}"] = None
                print(f"\tFixed inchi: {mf_df['true_inchi'][i]}")
    print(f"Total number of invalid matches: {invalid}")
    # print(mf_df["source_inchi"][570:572])
    # print(mf_df["true_inchi"][570:572])
    # print(mf_df.columns)
    assert mf_df["source_inchi"].equals(mf_df["true_inchi"])

mf_df.drop("source_inchi", axis=1, inplace=True)

mf_df.to_pickle(OUT_FILE)

print(f"Done combining data into pandas pickle at {OUT_FILE}")
