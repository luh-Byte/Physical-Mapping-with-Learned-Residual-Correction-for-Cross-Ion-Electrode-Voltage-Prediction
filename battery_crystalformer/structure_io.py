from __future__ import annotations

import ast
from typing import Any

import numpy as np
from pymatgen.core import Lattice, Structure


def structure_from_mp_dict(payload: dict[str, Any]) -> Structure:
    """Restore the pymatgen Structure form emitted by this repo's JSON serializer."""
    if "@module" in payload and "@class" in payload:
        return Structure.from_dict(payload)
    lattice_payload = payload.get("_lattice") or payload.get("lattice")
    sites_payload = payload.get("_sites") or payload.get("sites")
    if not lattice_payload or not sites_payload:
        raise ValueError("Structure payload has no lattice/sites")
    lattice = Lattice(_parse_array(lattice_payload.get("_matrix") or lattice_payload.get("matrix")))
    species = []
    frac_coords = []
    site_properties: dict[str, list[Any]] = {}
    for site in sites_payload:
        species_payload = site.get("_species") or site.get("species")
        data = species_payload.get("_data") if isinstance(species_payload, dict) else None
        if not data:
            raise ValueError("Site payload has no species data")
        if len(data) == 1 and next(iter(data.values())) == 1:
            species.append(next(iter(data.keys())))
        else:
            species.append({str(k): float(v) for k, v in data.items()})
        frac_coords.append(_parse_array(site.get("_frac_coords") or site.get("abc")))
        for key, value in (site.get("properties") or {}).items():
            site_properties.setdefault(key, []).append(value)
    return Structure(lattice, species, frac_coords, site_properties=site_properties)


def structure_to_jsonable(structure: Structure) -> dict[str, Any]:
    return structure.as_dict()


def _parse_array(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value.replace("\n", " ")
        try:
            return ast.literal_eval(cleaned)
        except (ValueError, SyntaxError):
            arr = np.fromstring(cleaned.replace("[", " ").replace("]", " "), sep=" ")
            if arr.size == 9:
                return arr.reshape(3, 3)
            return arr
    return value
