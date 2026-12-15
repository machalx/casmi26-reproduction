def rules_report(result) -> str:
    """What the hard rules did in one run: candidates rejected by each, and rule H8's check."""
    rejected = ", ".join(f"{name}: {count}" for name, count in result.rejected_candidates.items())
    return (
        f"Candidates rejected by a hard rule: {rejected}; molecules whose spectra disagree on the mass (H8): "
        f"{result.inconsistent_mass_molecules}"
    )
