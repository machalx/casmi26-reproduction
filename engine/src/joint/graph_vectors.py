
import multiprocessing
from collections.abc import Sequence

import numpy as np
import torch
from rdkit import Chem, rdBase

from src.graph.datamodels import StructureGraph
from src.graph.features import structure_graph
from src.graph.network import GraphBatch, GraphEncoderNetwork

# The largest structure the fragment generator reads (`src.forward.candidate_features.MAX_ATOMS`): the encoder never
# saw a larger one, so a larger one has no row.
MAX_ATOMS = 96
# Atoms in a batch, padding included: the batch's size follows its structures' size.
BATCH_ATOMS = 16_384


def graph_of(smiles: str, max_atoms: int = MAX_ATOMS) -> StructureGraph | None:
    """The graph the encoder reads; None for a structure RDKit can't read or of more than `max_atoms` heavy atoms."""
    try:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or not 0 < molecule.GetNumAtoms() <= max_atoms:
            return None
        return structure_graph(molecule)
    except Exception:
        return None


def structure_graphs(smiles: Sequence[str], workers: int) -> list[StructureGraph | None]:
    """Each structure's graph, on `workers` processes."""
    if workers <= 1 or len(smiles) < 1_000:
        return [graph_of(text) for text in smiles]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(graph_of, smiles, chunksize=256)


def graph_batch(graphs: Sequence[StructureGraph]) -> GraphBatch:
    """Graphs padded to the largest: atoms, their mask, path distances and bonds."""
    count = len(graphs)
    atoms = max(graph.atom_count for graph in graphs)
    atom_features = np.zeros((count, atoms, graphs[0].atom_features.shape[1]), dtype=np.int64)
    atom_mask = np.zeros((count, atoms), dtype=bool)
    distances = np.zeros((count, atoms, atoms), dtype=np.int64)
    bonds = np.zeros((count, atoms, atoms), dtype=np.int64)
    for row, graph in enumerate(graphs):
        n = graph.atom_count
        atom_features[row, :n] = graph.atom_features
        atom_mask[row, :n] = True
        distances[row, :n, :n] = graph.distances
        bonds[row, graph.bond_atoms[:, 0], graph.bond_atoms[:, 1]] = graph.bond_codes
        bonds[row, graph.bond_atoms[:, 1], graph.bond_atoms[:, 0]] = graph.bond_codes
    return GraphBatch(
        torch.from_numpy(atom_features),
        torch.from_numpy(atom_mask),
        torch.from_numpy(distances),
        torch.from_numpy(bonds),
    )


class GraphRepresenter:
    """The frozen graph encoder's representation of structures: 768 numbers each."""

    def __init__(self, graph_encoder: GraphEncoderNetwork, device: torch.device, batch_atoms: int = BATCH_ATOMS):
        self.graph_encoder = graph_encoder.to(device).eval()
        for parameter in self.graph_encoder.parameters():
            parameter.requires_grad_(False)
        self.device = device
        self.batch_atoms = batch_atoms

    def represent(self, graphs: Sequence[StructureGraph]) -> np.ndarray:
        """[len(graphs), 3 x the encoder's width] float32 (768 for `fg-s1-a`): the atom states' mean, their
        largest values, the graph vector. Graphs are batched by size, so a batch holds little padding; the rows come
        back in `graphs`' order."""
        representations = np.zeros((len(graphs), 3 * self.graph_encoder.config.width), dtype=np.float32)
        order = np.argsort([graph.atom_count for graph in graphs], kind="stable")
        start = 0
        while start < len(order):
            end = start + 1
            # Grow the batch while its padded size stays under the budget (atoms are sorted, so the last is largest).
            while end < len(order) and (end - start + 1) * graphs[order[end]].atom_count <= self.batch_atoms:
                end += 1
            chosen = order[start:end]
            representations[chosen] = self._represent_batch([graphs[i] for i in chosen])
            start = end
        return representations

    def _represent_batch(self, graphs: Sequence[StructureGraph]) -> np.ndarray:
        batch = graph_batch(graphs).to(self.device)
        with torch.no_grad():
            graph_vector, atom_states = self.graph_encoder(batch)
            mask = batch.atom_mask.unsqueeze(-1)
            counts = mask.sum(dim=1).clamp(min=1)
            mean = (atom_states * mask).sum(dim=1) / counts
            largest = atom_states.masked_fill(~mask, float("-inf")).amax(dim=1)
            return torch.cat([mean, largest, graph_vector], dim=1).float().cpu().numpy()
