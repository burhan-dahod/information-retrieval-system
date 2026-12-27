import array

class UncompressedPostings:
    @staticmethod
    def encode(postings_list):
        """Encodes postings_list into a stream of bytes."""
        return array.array("L", postings_list).tobytes()

    @staticmethod
    def decode(encoded_postings_list):
        """Decodes postings_list from a stream of bytes."""
        decoded_postings_list = array.array("L")
        decoded_postings_list.frombytes(encoded_postings_list)
        return decoded_postings_list.tolist()


class CompressedPostings:
    #If you need any extra helper methods you can add them here
    @staticmethod
    def _encode_number(n):
        """Encodes a single non-negative integer using Variable Byte encoding"""
        bytes_list = []
        while True:
            # Prepend the lowest 7 bits
            bytes_list.insert(0, n & 0x7F)
            if n < 128:
                break
            n >>= 7
        # Set the continuation bit (MSB) of the terminal byte to 1
        bytes_list[-1] |= 0x80
        return bytes_list

    @staticmethod
    def encode(postings_list):
        """Encodes `postings_list` using gap encoding with variable byte 
        encoding for each gap

        Parameters
        ----------
        postings_list: List[int]
            The postings list to be encoded

        Returns
        -------
        bytes: 
            Bytes reprsentation of the compressed postings list 
            (as produced by `array.tobytes` function)
        """
        if not postings_list:
            return b""

        encoded_bytes = bytearray()
        prev_doc_id = 0

        for doc_id in postings_list:
            gap = doc_id - prev_doc_id
            encoded_bytes.extend(CompressedPostings._encode_number(gap))
            prev_doc_id = doc_id

        return bytes(encoded_bytes)



    @staticmethod
    def decode(encoded_postings_list):
        """Decodes a byte representation of compressed postings list

        Parameters
        ----------
        encoded_postings_list: bytes
            Bytes representation as produced by `CompressedPostings.encode` 

        Returns
        -------
        List[int]
            Decoded postings list (each posting is a docIds)
        """
        if not encoded_postings_list:
            return []

        postings = []
        cumulative_doc_id = 0
        current_gap = 0

        for b in encoded_postings_list:
            if b < 128:
                # Continuation bit is 0: more bytes follow for this gap
                current_gap = (current_gap << 7) | b
            else:
                # Continuation bit is 1: terminal byte for this gap
                current_gap = (current_gap << 7) | (b & 0x7F)
                cumulative_doc_id += current_gap
                postings.append(cumulative_doc_id)
                current_gap = 0

        return postings

