"""Local lookup and CPU inference for the exported ComboBC models."""

from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"
PROTOCOLS = {"LTO": "Leave-triplet-out", "LPO": "Leave-pair-out"}


def canonicalize(value: str, label: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"Enter a SMILES for {label}.")
    if len(value) > 2048:
        raise ValueError(f"The SMILES for {label} exceeds 2,048 characters.")
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(value, params)
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError(f"The SMILES for {label} is invalid.")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


@lru_cache(maxsize=7)
def load_cpu_model(path: Path):
    import torch

    # Small batches run efficiently without assigning every host core to one request.
    torch.set_num_threads(2)
    return torch.jit.load(str(path), map_location="cpu").eval()


class ComboBC:
    def __init__(self):
        self.catalog = json.loads((ASSETS / "catalog.json").read_text(encoding="utf-8"))
        self.studies = self.catalog["studies"]
        self.cells = self.catalog["cells"]
        self.study_cells = self.catalog["study_cells"]
        self.drug_names = self.catalog["drug_names"]
        self.example = self.catalog["example"]
        with np.load(ASSETS / "features.npz", allow_pickle=False) as data:
            self.drug_index = {smiles: i for i, smiles in enumerate(data["smiles"].tolist())}
            self.cell_index = {cell: i for i, cell in enumerate(data["cell_ids"].tolist())}
            self.embeddings = data["embeddings"]
            self.profiles = data["profiles"]
        self.observed = pd.read_csv(ASSETS / "observed.csv.gz", float_precision="round_trip")
        self.tokenizer = json.loads((ASSETS / "map_tokenizer.json").read_text(encoding="utf-8"))
        self.token_pattern = re.compile(self.tokenizer["pattern"])

    def drug_name(self, smiles: str, fallback: str) -> str:
        index = self.drug_index.get(smiles)
        return (self.drug_names[index] or fallback) if index is not None else fallback

    def lookup(self, a: str, b: str) -> pd.DataFrame:
        ids = (self.drug_index.get(a), self.drug_index.get(b))
        columns = ["Dataset", "Cell line", "DepMap ID", "Measured Loewe"]
        if None in ids:
            return pd.DataFrame(columns=columns)
        a_id, b_id = sorted(ids)
        records = self.observed.loc[
            self.observed["drug_a"].eq(a_id) & self.observed["drug_b"].eq(b_id)
        ]
        return (
            records.assign(Dataset=records["study"].map(self.studies),
                           **{"Cell line": records["cell_id"].map(self.cells)})
            .rename(columns={"cell_id": "DepMap ID", "loewe": "Measured Loewe"})
            .loc[:, columns]
            .sort_values(["Dataset", "Cell line"], ignore_index=True)
        )

    @lru_cache(maxsize=256)
    def _encode_new_smiles(self, smiles: str) -> np.ndarray:
        import torch

        tokens = self.token_pattern.findall(smiles)
        vocab = self.tokenizer["vocab"]
        if "".join(tokens) != smiles or any(token not in vocab for token in tokens):
            raise ValueError("A submitted SMILES contains tokens outside the MAP encoder vocabulary.")
        sequence = [self.tokenizer["begin"], *tokens, self.tokenizer["end"]]
        if len(sequence) > self.tokenizer["max_tokens"]:
            raise ValueError("A submitted SMILES exceeds the MAP encoder’s token limit.")
        ids = torch.tensor([vocab[token] for token in sequence], dtype=torch.long)
        encoder = load_cpu_model(ASSETS / "map_encoder.pt")
        with torch.inference_mode():
            return encoder(ids).numpy()

    def _embedding(self, smiles: str) -> np.ndarray:
        index = self.drug_index.get(smiles)
        return self.embeddings[index] if index is not None else self._encode_new_smiles(smiles)

    def predict(self, a: str, b: str, study: str, protocol: str) -> pd.DataFrame:
        import torch

        if study not in self.studies or protocol not in PROTOCOLS:
            raise ValueError("Choose a supported dataset and split.")
        cell_ids = self.study_cells[study]
        drugs = np.stack([self._embedding(a), self._embedding(b)])
        profiles = self.profiles[[self.cell_index[cell] for cell in cell_ids]]
        model = load_cpu_model(MODELS / f"{study}_{protocol}.pt")
        with torch.inference_mode():
            scores = model(torch.from_numpy(drugs), torch.from_numpy(profiles)).numpy()
        if scores.shape != (5, len(cell_ids)) or not np.isfinite(scores).all():
            raise RuntimeError("Unexpected output from the ComboBC ensemble.")
        return pd.DataFrame({
            "Cell line": [self.cells[cell] for cell in cell_ids],
            "DepMap ID": cell_ids,
            "Predicted Loewe": scores.mean(axis=0, dtype=np.float64),
        })
