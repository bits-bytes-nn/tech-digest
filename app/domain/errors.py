"""Failures the application handles and an adapter raises."""


class ObjectChanged(Exception):
    """An object another run wrote first, so this write was refused."""
