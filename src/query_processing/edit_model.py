import math
from collections import Counter
from tqdm import tqdm


class BaseEditProbabilityModel:
    def get_edit_logp(self, edited, original):
        """Gets the log-probability of editing `original` to arrive at `edited`."""
        raise NotImplementedError


class UniformEditProbabilityModel(BaseEditProbabilityModel):
    def __init__(self, edit_prob=0.05):
        self.edit_prob = edit_prob

    def get_edit_logp(self, edited, original):
        if edited == original:
            return math.log(1.0 - self.edit_prob)
        return math.log(self.edit_prob)


class Edit:
    """Represents a single edit in Damerau-Levenshtein distance."""

    INSERTION = 1
    DELETION = 2
    TRANSPOSITION = 3
    SUBSTITUTION = 4

    def __init__(self, edit_type, c1=None, c2=None):
        self.edit_type = edit_type
        self.c1 = c1
        self.c2 = c2


class EmpiricalEditProbabilityModel(BaseEditProbabilityModel):
    START_CHAR = ""
    NO_EDIT_PROB = 0.92

    def __init__(self, training_set_path="data/pa2-data/training_set/edit1s.txt"):
        self.unigram_counts = Counter()
        self.bigram_counts = Counter()
        self.alphabet_size = 0

        self.edit_counts = {
            edit_type: Counter()
            for edit_type in (
                Edit.INSERTION,
                Edit.DELETION,
                Edit.SUBSTITUTION,
                Edit.TRANSPOSITION,
            )
        }

        with open(training_set_path, "r", encoding="utf-8", errors="ignore") as training_set:
            for example in tqdm(training_set, total=819722, desc="Loading edit model"):
                parts = example.strip().split("\t")
                if len(parts) != 2:
                    continue
                edited, original = parts

                self.unigram_counts.update(original)
                if original:
                    self.unigram_counts[self.START_CHAR] += 1
                    self.bigram_counts[(self.START_CHAR, original[0])] += 1
                    if len(original) > 1:
                        self.bigram_counts.update(zip(original, original[1:]))

                edit = self.get_edit(edited, original)
                if edit is not None:
                    self.edit_counts[edit.edit_type][(edit.c1, edit.c2)] += 1

        self.alphabet_size = sum(
            1 for c in self.unigram_counts.keys() if c != self.START_CHAR
        )

    def get_edit(self, edited, original):
        if edited == original:
            return None

        len_e = len(edited)
        len_o = len(original)

        i = 0
        while i < len_e and i < len_o and edited[i] == original[i]:
            i += 1

        if len_e == len_o - 1:
            prev_char = original[i - 1] if i > 0 else self.START_CHAR
            return Edit(Edit.DELETION, prev_char, original[i])

        if len_e == len_o + 1:
            prev_char = original[i - 1] if i > 0 else self.START_CHAR
            return Edit(Edit.INSERTION, prev_char, edited[i])

        if len_e == len_o:
            if (
                i + 1 < len_o
                and edited[i] == original[i + 1]
                and edited[i + 1] == original[i]
                and edited[i + 2 :] == original[i + 2 :]
            ):
                return Edit(Edit.TRANSPOSITION, original[i], original[i + 1])
            return Edit(Edit.SUBSTITUTION, edited[i], original[i])

        return None

    def get_edit_logp(self, edited, original):
        if edited == original:
            return math.log(self.NO_EDIT_PROB)

        edit = self.get_edit(edited, original)
        if edit is None:
            return math.log(self.NO_EDIT_PROB)

        v = self.alphabet_size
        count_edit = self.edit_counts[edit.edit_type][(edit.c1, edit.c2)]

        if edit.edit_type == Edit.SUBSTITUTION:
            count_context = self.unigram_counts[edit.c2]
        elif edit.edit_type == Edit.INSERTION:
            count_context = self.unigram_counts[edit.c1]
        elif edit.edit_type in (Edit.DELETION, Edit.TRANSPOSITION):
            count_context = self.bigram_counts[(edit.c1, edit.c2)]
        else:
            return math.log(self.NO_EDIT_PROB)

        prob = (count_edit + 1.0) / (count_context + v)
        return math.log(prob)