"""
Name -> function registry.

A method is selected by --method. Registering by decorator means adding a new
one is a new file in semfo/methods/ plus one import in methods/__init__.py,
never an edit to main.py.

    from semfo.registry import METHODS

    @METHODS.register('semfo')
    def semfo(functions, config, callback=None, logger=None):
        ...
"""


class Registry:

    def __init__(self, kind):
        self.kind = kind
        self._entries = {}

    def register(self, name):
        def decorator(obj):
            if name in self._entries:
                raise ValueError(f'{self.kind} {name!r} is registered twice.')
            self._entries[name] = obj
            return obj
        return decorator

    def get(self, name):
        if name not in self._entries:
            raise ValueError(f'Unknown {self.kind} {name!r}. Choose one of {self.names()}.')
        return self._entries[name]

    def names(self):
        return sorted(self._entries)

    def __contains__(self, name):
        return name in self._entries


METHODS = Registry('method')
