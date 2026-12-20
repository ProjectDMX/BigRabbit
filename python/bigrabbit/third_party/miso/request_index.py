"""Consumer-owned tuple-key state partitioned by request identity.

The existing (request, monitor, generation) interface remains available, but
retirement detaches one request bucket without scanning unrelated requests.
Releasing Python objects still costs O(the retired request's own state).
"""
from collections.abc import MutableMapping, MutableSet


class RequestMap(MutableMapping):
    def __init__(self):
        self._requests = {}
        self._size = 0

    def __getitem__(self, key):
        return self._requests[key[0]][key]

    def __setitem__(self, key, value):
        bucket = self._requests.setdefault(key[0], {})
        if key not in bucket:
            self._size += 1
        bucket[key] = value

    def __delitem__(self, key):
        bucket = self._requests[key[0]]
        del bucket[key]
        self._size -= 1
        if not bucket:
            del self._requests[key[0]]

    def __iter__(self):
        for bucket in self._requests.values():
            yield from bucket

    def __len__(self):
        return self._size

    def clear(self):
        self._requests.clear()
        self._size = 0

    def release(self, request):
        bucket = self._requests.pop(request, ())
        self._size -= len(bucket)

    def retire_generations(self, generations):
        # Registry retirement is rare and may span requests. Do not replace
        # this indexed container with a flat dict after reconfiguration.
        for key in tuple(self):
            if key[1:] in generations:
                del self[key]


class RequestSet(MutableSet):
    def __init__(self):
        self._data = RequestMap()

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def add(self, key):
        self._data[key] = True

    def discard(self, key):
        self._data.pop(key, None)

    def clear(self):
        self._data.clear()

    def release(self, request):
        self._data.release(request)

    def retire_generations(self, generations):
        self._data.retire_generations(generations)
