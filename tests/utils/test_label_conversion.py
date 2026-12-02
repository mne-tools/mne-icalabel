"""Tests for the internal ICA label conversions."""

from mne_icalabel._labels import _labels_by_component, _merge_ica_labels
from mne_icalabel.config import ICA_LABELS_TO_MNE


def test_gui_label_roundtrip():
    """Every display label survives a round trip via the ICA labels mapping."""
    selected = dict(enumerate(ICA_LABELS_TO_MNE))
    labels = {"unrecognized": [0]}

    _merge_ica_labels(labels, selected)
    _merge_ica_labels(labels, selected)

    assert labels["unrecognized"] == [0]
    assert _labels_by_component(labels) == {
        component: ICA_LABELS_TO_MNE[label] for component, label in selected.items()
    }
    assert all(
        labels[label] == [component]
        for component, label in enumerate(ICA_LABELS_TO_MNE.values())
    )


def test_existing_labels_keep_their_precedence():
    """TSV export keeps the last recognized label and ignores unknown labels."""
    labels = {"brain": [0, 1], "muscle": [1, 1], "unknown": [1, 2]}

    assert _labels_by_component(labels) == {0: "brain", 1: "muscle"}
    assert _labels_by_component({}) == {}
    assert _labels_by_component(None) == {}


def test_empty_gui_selection_preserves_existing_labels():
    """Saving an empty selection retains pre-existing keys and component order."""
    labels = {"eog": [2, 0], "unrecognized": [1]}

    _merge_ica_labels(labels, {})

    assert list(labels)[:2] == ["eog", "unrecognized"]
    assert labels["eog"] == [2, 0]
    assert labels["unrecognized"] == [1]
    assert all(
        labels[label] == [] for label in ICA_LABELS_TO_MNE.values() if label != "eog"
    )
