
import torch


class WritingState:
    """The cached states of a beam's partial structures, read beside each of a molecule's spectra."""

    def __init__(
        self,
        self_keys: list[torch.Tensor | None],
        self_values: list[torch.Tensor | None],
        cross_keys: list[torch.Tensor],
        cross_values: list[torch.Tensor],
        memory_open: torch.Tensor,
        remaining: torch.Tensor,
        hydrogens: torch.Tensor,
        length: int,
        start: torch.Tensor | None = None,
    ):
        # A layer's keys and values of the tokens fed so far: (beams, spectra, heads, tokens, head size); None before
        # the first step.
        self.self_keys = self_keys
        self.self_values = self_values
        # A layer's keys and values of the memory: (spectra, heads, memory places, head size).
        self.cross_keys = cross_keys
        self.cross_values = cross_values
        # Where a spectrum's memory may be attended to, True for a place that is not padding: (spectra, 1, 1, places).
        self.memory_open = memory_open
        # The heavy atoms of each element not yet written before the next token: (beams, budget elements).
        self.remaining = remaining
        # The formula's hydrogens: (1,).
        self.hydrogens = hydrogens
        # The tokens fed so far, the start included: the next token's position.
        self.length = length
        # What the start token gains from the conditioning streams, one row a spectrum (`stream_start_token`); None
        # for a writer without it.
        self.start = start

    @property
    def spectrum_count(self) -> int:
        return self.memory_open.shape[0]

    def reordered(self, beams: torch.Tensor) -> "WritingState":
        """The states of the beams `beams` (indices into this state's beams; one may repeat, one may be left out), in
        that order. The memory's states are shared and stay as they are."""
        return WritingState(
            [None if keys is None else keys.index_select(0, beams) for keys in self.self_keys],
            [None if values is None else values.index_select(0, beams) for values in self.self_values],
            self.cross_keys,
            self.cross_values,
            self.memory_open,
            self.remaining.index_select(0, beams),
            self.hydrogens,
            self.length,
            self.start,
        )
