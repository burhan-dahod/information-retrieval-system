class IdMap:
    """Helper class to store a bidirectional mapping between strings and integer IDs."""

    def __init__(self):
        self.str_to_id = {}
        self.id_to_str = []

    def __len__(self):
        """Return number of terms stored in the IdMap."""
        return len(self.id_to_str)

    def __contains__(self, s):
        """Check if string `s` is already in the IdMap without inserting it."""
        return s in self.str_to_id

    def _get_str(self, i):
        """Returns the string corresponding to a given id (`i`)."""
        return self.id_to_str[i]

    def _get_id(self, s):
        """Returns the id corresponding to a string (`s`).
        If `s` is not in the IdMap yet, assigns and returns a new id.
        """
        if s in self.str_to_id:
            return self.str_to_id[s]
        new_id = len(self.id_to_str)
        self.id_to_str.append(s)
        self.str_to_id[s] = new_id
        return new_id

    def __getitem__(self, key):
        """If `key` is an int, use _get_str; if `key` is a str, use _get_id."""
        if isinstance(key, int):
            return self._get_str(key)
        if isinstance(key, str):
            return self._get_id(key)
        raise TypeError(f"Expected int or str, got {type(key).__name__}")