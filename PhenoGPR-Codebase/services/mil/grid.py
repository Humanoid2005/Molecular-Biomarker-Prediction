import torch

# The 8 neighbouring grid cells of a patch.
OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def grid_neighbours(coordinates, patch_size):
    """-> (grid cell of each patch [N, 2], with one empty cell of padding on every side; neighbours [N, 8]: the
    patch in each of the 8 neighbouring cells, -1 = empty cell), by direct lookup in a padded dense grid index."""
    g = torch.round(coordinates / patch_size).long()
    g = g - g.min(0).values + 1
    width = int(g[:, 1].max()) + 2
    cells = g[:, 0] * width + g[:, 1]
    index = torch.full(((int(g[:, 0].max()) + 2) * width,), -1, dtype=torch.long, device=g.device)
    index[cells] = torch.arange(len(g), device=g.device)
    shifts = torch.tensor([dx * width + dy for dx, dy in OFFSETS], device=g.device)
    return g, index[cells[:, None] + shifts]


def grid_graph(coordinates, patch_size):
    """0/1 adjacency of the tissue grid, sparse CSR [N, N], no self loops: a patch is linked to the patches in its
    8 neighbouring grid cells, so tissue holes and separate fragments stay unlinked (a fixed-k kNN would bridge
    them). A @ h = the sum of v's neighbours. (Copied from Gigapath-Flash-GNN-Codebase/services/mil/GNN.py.)"""
    g, neighbours = grid_neighbours(coordinates, patch_size)  # [N, 8]; -1 = empty cell
    n = len(g)
    present = neighbours >= 0
    columns = torch.where(present, neighbours, n).sort(1).values  # empty cells (n) sort last in each row
    degree = present.sum(1)
    columns = columns[torch.arange(len(OFFSETS), device=g.device) < degree[:, None]]
    crow = torch.cat([degree.new_zeros(1), degree.cumsum(0)])
    return torch.sparse_csr_tensor(crow, columns, torch.ones(len(columns), device=g.device), (n, n))
