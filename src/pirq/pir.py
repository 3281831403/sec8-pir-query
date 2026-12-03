"""Two-half Paillier computational PIR with a homomorphic fold.

Protocol contract (see README.md):

1. Key: the public modulus is the product of two large primes deterministically
   derived from a 32 byte seed; the generator is ``n + 1``.  The secret holds
   ``p``, ``q``, the Carmichael value ``lambda = lcm(p - 1, q - 1)`` and
   ``mu = lambda**-1 mod n`` with ``lambda * mu == 1 (mod n)``.  A seed whose
   length is not exactly 32 bytes is rejected.
2. Query: a library has 1..8 rows and the row index is zero based.  The query
   vector is encrypted as two independent halves, generated deterministically
   from the 16 byte random nonce so that the two halves differ item by item and
   repeating a query with the same nonce reproduces the same vector.
3. Answer: the server folds the database row by row with the Paillier
   homomorphic property, compressing the whole library to one ciphertext per
   half.  Database length must match the query length and every element must be
   an integer in 0..255.  Query/answer ciphertexts stay in ``[1, n**2)`` and
   are coprime with ``n``.
4. Verification: the structural check inspects both answer halves for count
   (exactly two), range and coprimality; any defect makes it return ``False``.
   Calling it outside the ``answered`` phase raises ``ValueError``.
5. Extraction: both halves are decrypted independently and their results must
   be exactly equal; otherwise ``ValueError``.  The recovered row must lie in
   0..255.  The result is the selected row and changing any other row does not
   affect it.
6. Order and purity: query -> answer -> verify -> extract must advance in
   order; repeating an answer or skipping a stage raises.  Every operation is
   deterministic and never mutates the session or inputs passed in.
"""

from __future__ import annotations

import hashlib
import math

_KEY_BITS = 96
_MAX_SIZE = 8
_MAX_MESSAGE = 255
_SEED_LENGTH = 32
_NONCE_LENGTH = 16
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _is_prime(value):
    """Deterministic-enough Miller-Rabin primality test for the derived primes."""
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
    """Derive the first prime candidate (in attempt order) from the seed."""
    for attempt in range(4096):
        candidate = int.from_bytes(
            hashlib.sha256(
                label
                + seed
                + counter.to_bytes(4, "big")
                + attempt.to_bytes(4, "big")
            ).digest(),
            "big",
        )
        candidate |= (1 << (_KEY_BITS - 1)) | 1
        if _is_prime(candidate):
            return candidate
    raise ValueError("invalid seed")


def _l_function(value, modulus):
    """Paillier L function: ``L(x) = (x - 1) // n``."""
    return (value - 1) // modulus


def keygen(seed):
    """Derive a Paillier key pair from exactly 32 seed bytes."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != _SEED_LENGTH:
        raise ValueError("invalid seed")
    seed = bytes(seed)
    first = _prime(seed, b"pir-p|", 1)
    second = _prime(seed, b"pir-q|", 2)
    if first == second:
        raise ValueError("invalid seed")
    modulus = first * second
    # Carmichael function of n = p*q: lcm(p - 1, q - 1).
    lambda_value = (
        (first - 1) // math.gcd(first - 1, second - 1) * (second - 1)
    )
    generator = modulus + 1
    # mu is the modular inverse of lambda modulo n; lambda * mu == 1 (mod n).
    mu = pow(lambda_value, -1, modulus)
    return {
        "public": {"n": modulus, "g": generator},
        "secret": {
            "p": first,
            "q": second,
            "lambda": lambda_value,
            "mu": mu,
        },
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


def _public_key(key):
    """Accept either a public key dict or a full ``keygen`` bundle."""
    if isinstance(key, dict) and "n" not in key and isinstance(key.get("public"), dict):
        key = key["public"]
    return _check_public(key)


def _check_ciphertext(value, modulus):
    if type(value) is not int or not (1 <= value < modulus * modulus):
        raise ValueError("invalid ciphertext")
    if math.gcd(value, modulus) != 1:
        raise ValueError("invalid ciphertext")
    return value


def _derived_randomiser(n, nonce):
    """Deterministically derive a unit randomiser in ``[1, n)`` from a nonce."""
    salt = 1
    while True:
        digest = hashlib.sha256(
            b"pir-nonce|" + bytes(nonce) + salt.to_bytes(4, "big")
        ).digest()
        randomiser = int.from_bytes(digest, "big") % n
        if randomiser > 1 and math.gcd(randomiser, n) == 1:
            return randomiser
        salt += 1


def encrypt(public, message, nonce):
    """Encrypt one small integer with a deterministic 16 byte nonce.

    Standard Paillier encryption with ``g = n + 1``::

        c = g**m * r**n (mod n**2)

    where ``r`` is a seed/nonce-derived unit modulo ``n``.  The construction is
    deterministic: the same ``(public, message, nonce)`` always yields the
    same ciphertext.
    """
    public = _public_key(public)
    if type(message) is not int or not (0 <= message <= _MAX_MESSAGE):
        raise ValueError("invalid message")
    if not isinstance(nonce, (bytes, bytearray)) or len(nonce) != _NONCE_LENGTH:
        raise ValueError("invalid nonce")
    modulus = public["n"]
    square = modulus * modulus
    randomiser = _derived_randomiser(modulus, nonce)
    return (
        pow(public["g"], message, square)
        * pow(randomiser, modulus, square)
    ) % square


def build_query(keys, index, size, nonce):
    """Stage 1: encrypt two independent unit vectors for one row index."""
    public = _public_key(keys)
    if type(size) is not int or not (1 <= size <= _MAX_SIZE):
        raise ValueError("invalid size")
    if type(index) is not int or not (0 <= index < size):
        raise ValueError("invalid index")
    if not isinstance(nonce, (bytes, bytearray)) or len(nonce) != _NONCE_LENGTH:
        raise ValueError("invalid nonce")
    nonce = bytes(nonce)

    halves = []
    for half in (1, 2):
        row = []
        for position in range(size):
            # Unit vector: exactly the selected zero-based row carries 1.
            message = 1 if position == index else 0
            # Independent per-half, per-position nonce derived from the single
            # master random number; distinct (half, position) -> distinct entry.
            entry = hashlib.sha256(
                b"pir-q|" + nonce + bytes([half, position])
            ).digest()[:_NONCE_LENGTH]
            row.append(encrypt(public, message, entry))
        halves.append(row)

    return {
        "phase": "queried",
        "public": public,
        "size": size,
        "index": index,
        "queries": (halves[0], halves[1]),
        "answers": None,
    }


def _check_database(database, size):
    if not isinstance(database, (list, tuple)) or len(database) != size:
        raise ValueError("invalid database")
    for value in database:
        if type(value) is not int or not (0 <= value <= _MAX_MESSAGE):
            raise ValueError("invalid database")
    return list(database)


def _check_queried_state(state):
    if not isinstance(state, dict) or state.get("phase") != "queried":
        raise ValueError("bad phase")
    size = state.get("size")
    if type(size) is not int or not (1 <= size <= _MAX_SIZE):
        raise ValueError("invalid session")
    queries = state.get("queries")
    if not isinstance(queries, (tuple, list)) or len(queries) != 2:
        raise ValueError("invalid query")
    for query in queries:
        if not isinstance(query, (list, tuple)) or len(query) != size:
            raise ValueError("invalid query")
    return size, queries


def answer(keys, database, state):
    """Stage 2: homomorphically fold the database into one ciphertext per half."""
    public = _public_key(keys)
    size, queries = _check_queried_state(state)
    modulus = public["n"]
    square = modulus * modulus
    database = _check_database(database, size)

    answers = []
    for query in queries:
        product = 1
        for ciphertext, value in zip(query, database):
            _check_ciphertext(ciphertext, modulus)
            # c_i ** db[i] multiplies the encrypted row contribution; reduce
            # after every step so the folded ciphertext stays inside mod n**2.
            product = product * pow(ciphertext, value, square) % square
        # The fold of valid units is itself a valid unit in [1, n**2).
        _check_ciphertext(product, modulus)
        answers.append(product)

    # Copy-on-write: never mutate the caller's session.
    answered = dict(state)
    answered["answers"] = (answers[0], answers[1])
    answered["phase"] = "answered"
    return answered


def verify_answer(state):
    """Stage 3: structural check of both answer halves.

    Returns ``True`` only when both halves exist (exactly two), are integers
    in ``[1, n**2)`` and are coprime with ``n``, and the embedded query shape
    is consistent.  Any structural defect yields ``False``; a call outside the
    ``answered`` phase raises ``ValueError``.
    """
    if not isinstance(state, dict) or state.get("phase") != "answered":
        raise ValueError("bad phase")

    public = state.get("public")
    if not isinstance(public, dict):
        return False
    modulus = public.get("n")
    if type(modulus) is not int or modulus < 3:
        return False

    size = state.get("size")
    if type(size) is not int or not (1 <= size <= _MAX_SIZE):
        return False

    answers = state.get("answers")
    if not isinstance(answers, (tuple, list)) or len(answers) != 2:
        return False
    for value in answers:
        if type(value) is not int or not (1 <= value < modulus * modulus):
            return False
        if math.gcd(value, modulus) != 1:
            return False

    queries = state.get("queries")
    if not isinstance(queries, (tuple, list)) or len(queries) != 2:
        return False
    for query in queries:
        if not isinstance(query, (tuple, list)) or len(query) != size:
            return False

    return True


def _decrypt_half(ciphertext, keys):
    public = keys["public"]
    secret = keys["secret"]
    modulus = public["n"]
    square = modulus * modulus
    lambda_value = secret["lambda"]
    mu = secret["mu"]
    lifted = pow(ciphertext, lambda_value, square)
    return _l_function(lifted, modulus) * mu % modulus


def extract(keys, state):
    """Stage 4: decrypt both halves, require equality and a legal row value."""
    if not isinstance(keys, dict):
        raise ValueError("invalid private key")
    secret = keys.get("secret")
    public = keys.get("public")
    if (
        not isinstance(secret, dict)
        or not isinstance(public, dict)
        or type(public.get("n")) is not int
        or "lambda" not in secret
        or "mu" not in secret
    ):
        # The public-only bundle used by the phase-ordering test lands here.
        raise ValueError("invalid private key")

    if not isinstance(state, dict) or state.get("phase") != "answered":
        raise ValueError("bad phase")
    if not verify_answer(state):
        raise ValueError("invalid answer")

    # Decrypt both halves independently; neither is returned on disagreement.
    recovered = [_decrypt_half(ciphertext, keys) for ciphertext in state["answers"]]
    if recovered[0] != recovered[1]:
        raise ValueError("answer mismatch")

    value = recovered[0]
    if type(value) is not int or not (0 <= value <= _MAX_MESSAGE):
        raise ValueError("answer out of range")

    extracted = dict(state)
    extracted["value"] = value
    extracted["phase"] = "extracted"
    return extracted, value
