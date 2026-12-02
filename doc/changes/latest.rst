.. NOTE: we use cross-references to highlight new functions and classes.
   Please follow the examples below, so the changelog page will have a link to
   the function/class documentation.

.. NOTE: there are 3 separate sections for changes, based on type:
   - "Enhancements" for new features
   - "Bugs" for bug fixes
   - "API changes" for backward-incompatible changes

.. NOTE: You can use the :pr:`xx` and :issue:`xx` role to x-ref to a GitHub PR
   or issue from this project.

.. include:: ./authors.inc

.. _latest:

Version 0.11
============

- Raise an informative error when ICLabel is used on an ICA fitted on non-EEG channels, e.g. on
  combined MEG and EEG data (:issue:`133` by `Rafat Hossain`_)
- Clarify the fixed GUI component panels and how to open the separate ICA
  properties figure (:issue:`104` by `Zuolin Cheng`_)
