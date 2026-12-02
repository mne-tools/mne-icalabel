"""Conversions between component labels and MNE's ICA label mapping."""

from .config import ICA_LABELS_TO_MNE


def _merge_ica_labels(
    labels: dict[str, list[int]], component_labels: dict[int, str]
) -> None:
    """Add GUI labels to MNE's mapping without adding duplicate component IDs."""
    grouped = {label: [] for label in ICA_LABELS_TO_MNE.values()}
    for component, label in component_labels.items():
        grouped[ICA_LABELS_TO_MNE[label]].append(component)

    for label, components in grouped.items():
        existing = labels.setdefault(label, [])
        for component in components:
            if component not in existing:
                existing.append(component)


def _labels_by_component(labels: dict[str, list[int]] | None) -> dict[int, str]:
    """Return recognized labels by component, giving later labels precedence."""
    known = ICA_LABELS_TO_MNE.values()
    return {
        component: label
        for label, components in (labels or {}).items()
        if label in known
        for component in components
    }
