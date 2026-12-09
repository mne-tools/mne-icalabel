"""Conversions between component labels and MNE's ICA label mapping."""

from __future__ import annotations

from .config import ICA_LABELS_TO_MNE


def _merge_ica_labels(
    labels: dict[str, list[int]], component_labels: dict[int, str]
) -> None:
    """Convert GUI display labels (such as ``Eye``) to MNE keys and merge them."""
    grouped = {label: [] for label in ICA_LABELS_TO_MNE.values()}
    for component, label in component_labels.items():
        grouped[ICA_LABELS_TO_MNE[label]].append(component)

    for label, components in grouped.items():
        existing = labels.setdefault(label, [])
        for component in components:
            if component not in existing:
                existing.append(component)


def _labels_by_component(labels: dict[str, list[int]] | None) -> dict[int, str]:
    """Return MNE keys (such as ``eog``) by component, with later keys winning."""
    known = set(ICA_LABELS_TO_MNE.values())
    return {
        component: label
        for label, components in (labels or {}).items()
        if label in known
        for component in components
    }
