"""Bounded in-process storage for current-model extraction results.

Caller must hold the existing inference lock from lookup through compute/put.
A hit reconstructs a fresh object graph; bytes in the cache cannot be mutated
by callers. Capacity counts serialized payload bytes, not total process RSS.
"""
from collections import OrderedDict
import hashlib
import json


class ExtractionCache:
    def __init__(self, max_entries=4, max_bytes=8 * 1024 * 1024):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError('Cache bounds must be positive')
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self._stored_bytes = 0

    @staticmethod
    def key(samples, sample_rate, model_version, policy, extractor_version, extractor_config):
        metadata = {
            'dtype': samples.dtype.str,
            'shape': list(samples.shape),
            'sample_rate': sample_rate,
            'model_version': model_version,
            'policy': policy,
            'extractor_version': extractor_version,
            'extractor_config': extractor_config,
        }
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
        digest.update(b'\0')
        digest.update(samples.tobytes(order='C'))
        return digest.digest()

    def get(self, key):
        encoded = self._entries.get(key)
        if encoded is None:
            return None
        self._entries.move_to_end(key)
        return json.loads(encoded)

    def put(self, key, payload):
        encoded = json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._stored_bytes -= len(previous)
        if len(encoded) > self.max_bytes:
            return
        while self._entries and (len(self._entries) >= self.max_entries or self._stored_bytes + len(encoded) > self.max_bytes):
            _, evicted = self._entries.popitem(last=False)
            self._stored_bytes -= len(evicted)
        self._entries[key] = encoded
        self._stored_bytes += len(encoded)
