from __future__ import annotations

from pathlib import Path

import h5py


def describe_h5(path: str | Path) -> str:
    """Return a compact recursive description, including compound field shapes."""
    lines: list[str] = []
    with h5py.File(path, "r") as handle:
        def visitor(name: str, obj: h5py.Group | h5py.Dataset) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            lines.append(f"{name}: shape={obj.shape}, dtype={obj.dtype}")
            if obj.dtype.names:
                for field in obj.dtype.names:
                    dtype, offset = obj.dtype.fields[field][:2]
                    lines.append(f"  - {field}: dtype={dtype}, offset={offset}")

        handle.visititems(visitor)
    return "\n".join(lines)

