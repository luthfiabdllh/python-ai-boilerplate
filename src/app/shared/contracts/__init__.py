"""Cross-module contracts: the only thing modules may share.

One sub-package per module (`app.shared.contracts.<module>`) holding the
commands/queries other modules may dispatch, their result types and the events
other modules may subscribe to. Plain frozen dataclasses only: no domain
classes, no framework types. Keeping them plain is what lets a module be
extracted into its own service later (see docs/extraction.md).
"""
