# SPDX-FileCopyrightText: © 2025 Forschungszentrum Jülich GmbH
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared IO primitives: PairIO, resolve, clean_dictionary."""

import os
from collections import defaultdict

from data.utils import save, load_image


def resolve(val, divide_by=1000):
    """Return the array, loading from disk if the entry is a path."""
    if isinstance(val, str):
        return load_image(val, divide_by=divide_by).astype(float)
    if val is None:
        raise ValueError('channel is None — pair was marked as failed')
    return val


def clean_dictionary(d):
    """Recursively drop keys whose (nested) values are all None."""
    if not isinstance(d, dict):
        return d
    cleaned = {k: clean_dictionary(v) for k, v in d.items()}
    cleaned = {k: v for k, v in cleaned.items() if v is not None}
    return None if not cleaned else cleaned


class PairIO:
    """
    Standardized load → compute → save → release cycle for one pair_data entry.

    Usage:
        io = PairIO(pair_data, keep_data_in_memory)
        img = io.load('Rad757', divide_by=1000)
        ... compute ...
        io.save('Rad757', result, out_path)
        pair_data = io.flush()
    """

    def __init__(self, pair_data, keep_data_in_memory=False):
        self.pair_data = pair_data
        self.keep = keep_data_in_memory
        self._pending_saves = []   # (key, array, path, save_with)

    def load(self, key, divide_by=1000, source_path=None):
        val = self.pair_data[key]
        if val is None and source_path is not None:
            val = source_path
        return resolve(val, divide_by=divide_by)

    def load_multi(self, keys, divide_by=1000):
        return [self.load(k, divide_by=divide_by) for k in keys]

    def save(self, key, array, path, save_with=None):
        self._pending_saves.append((key, array, path, save_with))

    def save_multi(self, entries):
        for e in entries:
            self._pending_saves.append(e if len(e) == 4 else (*e, None))

    def flush(self):
        if not self._pending_saves:
            return self.pair_data

        groups = defaultdict(lambda: ([], []))
        for key, arr, path, mode in self._pending_saves:
            groups[mode][0].append(arr)
            groups[mode][1].append(path)
        for mode, (arrays, paths) in groups.items():
            save(arrays, paths) if mode is None else save(arrays, paths, save_with=mode)

        for key, arr, path, _ in self._pending_saves:
            self.pair_data[key] = arr if self.keep else path
        self._pending_saves = []
        return self.pair_data

    def mark_failed(self, reason, keys_to_nullify=()):
        self.pair_data['FAILURE'] = reason
        for k in keys_to_nullify:
            self.pair_data[k] = None
        self._pending_saves = []
        return self.pair_data

    def run_stage(self, inputs, outputs, compute, load=True, write=True,
                  input_divide_by=1000):
        """Encapsulate the load → compute → save → release decision for one stage."""
        inputs, outputs = list(inputs), list(outputs)
        out_paths = [p for _, p in outputs]
        all_exist = bool(out_paths) and all(os.path.exists(p) for p in out_paths)

        if not load or not all_exist:
            for key, source in inputs:
                if self.pair_data.get(key) is None and source is not None:
                    self.pair_data[key] = source
                self.pair_data[key] = self.load(key, divide_by=input_divide_by)

            self.pair_data = compute(self.pair_data)

            if write or not self.keep:
                self.save_multi([(k, self.pair_data[k], p) for k, p in outputs])
                self.pair_data = self.flush()

        elif self.keep:
            for key, path in outputs:
                self.pair_data[key] = self.load(key)
        else:
            for key, path in outputs:
                self.pair_data[key] = path

        return self.pair_data