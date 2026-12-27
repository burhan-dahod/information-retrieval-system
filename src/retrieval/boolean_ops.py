def sorted_intersect(list1, list2):
    """Intersects two ascending sorted lists and returns the sorted result."""
    result = []
    i = 0
    j = 0
    len1, len2 = len(list1), len(list2)

    while i < len1 and j < len2:
        val1 = list1[i]
        val2 = list2[j]

        if val1 == val2:
            result.append(val1)
            i += 1
            j += 1
        elif val1 < val2:
            i += 1
        else:
            j += 1

    return result