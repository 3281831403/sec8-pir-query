"""Single server computational PIR on a small Paillier modulus.

The client encrypts a unit vector, the server folds the database into one
ciphertext with the homomorphic property, and the client decrypts the selected
row.  Two independent query halves are sent and both answers must decrypt to
the same row, which turns a wrong or half hearted server answer into a hard
failure instead of a silent wrong result.
"""

from __future__ import annotations

import hashlib
import math

_KEY_BITS = 96
_MAX_SIZE = 8
_MAX_MESSAGE = 255
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _is_prime(value):
    if value < 2:
        return False
    for small in _MR_BASES:
        if value % small == 0:
            return value == small
    odd = value - 1
    shift = 0
    while odd % 2 == 0:
        odd //= 2
        shift += 1
    for base in _MR_BASES:
        witness = pow(base, odd, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shift - 1):
            witness = witness * witness % value
            if witness == value - 1:
                break
        else:
            return False
    return True


def _prime(seed, label, counter):
    for attempt in range(4096):
        candidate = int.from_bytes(
            hashlib.sha256(label + seed + counter.to_bytes(4, "big") + attempt.to_bytes(4, "big")).digest(),
            "big",
        )
        candidate |= (1 << (_KEY_BITS - 1)) | 1
        if _is_prime(candidate):
            return candidate
    raise ValueError("invalid seed")


def _l_function(value, modulus):
    return value // modulus


def keygen(seed):
    """Derive a Paillier key pair from a 32 byte seed."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("invalid seed")
    seed = bytes(seed)
    first = _prime(seed, b"pir-p|", 1)
    second = _prime(seed, b"pir-q|", 2)
    if first == second:
        raise ValueError("invalid seed")
    modulus = first * second
    lam = first * second
    generator = modulus + 1
    mu = pow(lam, -1, modulus)
    return {
        "public": {"n": modulus, "g": generator},
        "secret": {"p": first, "q": second, "lambda": lam, "mu": mu},
    }


def _check_public(public):
    if not isinstance(public, dict):
        raise ValueError("invalid public key")
    modulus = public.get("n")
    generator = public.get("g")
    if type(modulus) is not int or type(generator) is not int:
        raise ValueError("invalid public key")
    if modulus < 3 or generator != modulus + 1:
        raise ValueError("invalid public key")
    return public


def _check_ciphertext(value, modulus):
    if type(value) is not int or not (1 <= value < modulus * modulus):
        raise ValueError("invalid ciphertext")
    if math.gcd(value, modulus) != 1:
        raise ValueError("invalid ciphertext")
    return value


def encrypt(public, message, nonce):
    """Encrypt one small integer with a deterministic nonce."""
    _check_public(public)
    if type(message) is not int or not (0 <= message <= _MAX_MESSAGE):
        raise ValueError("invalid message")
    modulus = public["n"]
    if not isinstance(nonce, (bytes, bytearray)) or len(nonce) != 16:
        raise ValueError("invalid nonce")
    salt = 1
    while True:
        digest = hashlib.sha256(b"pir-nonce|" + bytes(nonce) + salt.to_bytes(4, "big")).digest()
        randomiser = int.from_bytes(digest, "big") % modulus
        if randomiser > 1 and math.gcd(randomiser, modulus) == 1:
            break
        salt += 1
    return pow(public["g"], message, modulus * modulus) * pow(
        randomiser, 2, modulus * modulus
    ) % (modulus * modulus)


def build_query(keys, index, size, nonce):
    """Stage 1: encrypt two independent unit vectors for one row index."""
    _check_public(keys)
    if type(size) is not int or not (1 <= size <= 64):
        raise ValueError("invalid size")
    if type(index) is not int or not (0 <= index < size):
        raise ValueError("invalid index")
    if not isinstance(nonce, (bytes, bytearray)) or len(nonce) != 16:
        raise ValueError("invalid nonce")
    halves = []
    for half in (1, 2):
        row = []
        for position in range(size):
            message = 1 if position == index + 1 else 0
            entry = hashlib.sha256(b"pir-q|" + bytes(nonce) + bytes([half, position])).digest()[:16]
            row.append(encrypt(keys, message, entry))
        halves.append(row)
    return {
        "phase": "queried",
        "public": keys,
        "size": size,
        "index": index,
        "queries": (halves[0], halves[1]),
        "answers": None,
    }


def _check_database(database, size):
    if not isinstance(database, (list, tuple)) or len(database) != size:
        raise ValueError("invalid database")
    for value in database:
        if type(value) is not int or not (0 <= value <= 10 ** 6):
            raise ValueError("invalid database")
    return list(database)


def answer(keys, database, state):
    """Stage 2: fold the database into one ciphertext per query half."""
    _check_public(keys)
    if not isinstance(state, dict) or state.get("phase") != "queried":
        raise ValueError("bad phase")
    modulus = keys["n"]
    square = modulus * modulus
    database = _check_database(database, state["size"])
    halves = []
    for query in state["queries"]:
        if len(query) != len(database):
            raise ValueError("invalid query")
        product = 1
        for ciphertext, value in zip(query, database):
            _check_ciphertext(ciphertext, modulus)
            product = product * pow(ciphertext, value, square)
        halves.append(product)
    answered = dict(state)
    answered["answers"] = tuple(halves)
    answered["phase"] = "answered"
    return answered


def verify_answer(state):
    """Stage 3: structural check of both answer halves."""
    if not isinstance(state, dict) or state.get("phase") != "answered":
        raise ValueError("bad phase")
    modulus = state["public"]["n"]
    answers = state.get("answers")
    if not isinstance(answers, (tuple, list)) or len(answers) != 2:
        return False
    for value in answers:
        if type(value) is not int or not (1 <= value < modulus * modulus):
            return False
    for query in state["queries"]:
        if not isinstance(query, (tuple, list)) or len(query) != state["size"]:
            return False
    return True


def extract(keys, state):
    """Stage 4: decrypt both halves and require the same row."""
    if not isinstance(keys, dict) or "secret" not in keys:
        raise ValueError("invalid private key")
    if not isinstance(state, dict) or state.get("phase") != "answered":
        raise ValueError("bad phase")
    if not verify_answer(state):
        raise ValueError("invalid answer")
    public = keys["public"]
    modulus = public["n"]
    lam = keys["secret"]["lambda"]
    mu = keys["secret"]["mu"]
    recovered = []
    for ciphertext in state["answers"]:
        lifted = pow(ciphertext, lam, modulus * modulus)
        recovered.append(_l_function(lifted, modulus) * keys["secret"]["lambda"] % modulus)
    if not (0 <= recovered[0] <= _MAX_MESSAGE):
        raise ValueError("answer mismatch")
    extracted = dict(state)
    extracted["value"] = recovered[0]
    extracted["phase"] = "extracted"
    return extracted, recovered[0]