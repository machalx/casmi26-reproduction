from cli.b_direct_fixed25 import read_packet
from cli.b_edit_inputs import checked


def source_fit_inventory(panel):
    checked(panel / "manifest.json", "6878d51f1380f132b4efc5bdd0861b5979d7aa7b1a39be2f697dfa834f9659be")
    roles = read_packet(panel, "roles.parquet").set_index("molecule_id")
    labels = ["connectivity_key", "inchikey14"]
    held = set(roles.loc[roles.part.eq("held"), labels].to_numpy().ravel())
    rows = read_packet(panel, "candidates.parquet")
    usable = rows.groupby("molecule_id", sort=False).filter(
        lambda g: roles.loc[g.name, "clean"] and set(g.key).isdisjoint(held)
    )
    ids = set(usable.molecule_id)
    if len(ids) != 164:
        raise ValueError("The original source model fit inventory differs")
    return ids, set(usable.key) | set(roles.loc[sorted(ids), labels].to_numpy().ravel())
