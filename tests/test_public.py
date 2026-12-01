"""Public contract tests for the two-half Paillier PIR."""

from __future__ import annotations

import pytest

from pirq import answer, build_query, encrypt, extract, keygen, verify_answer

SEED = bytes(range(32))
MODULUS = 7610398813061101440887052757107067476026975559022516341863973226117356090146699783056961800010354480059375210994431921357401772176030160826892727145229799
DATABASE = [7, 42, 255, 0, 13]
NONCE = bytes(range(16))


def test_public_keygen_shape() -> None:
    keys = keygen(SEED)
    public = keys["public"]
    secret = keys["secret"]
    assert public["n"] == MODULUS
    assert public["g"] == MODULUS + 1
    assert secret["p"] * secret["q"] == MODULUS
    assert secret["lambda"] * secret["mu"] % MODULUS == 1
    with pytest.raises(ValueError):
        keygen(b"short")


def test_public_encrypt_round_trip() -> None:
    keys = keygen(SEED)
    public = keys["public"]
    square = public["n"] * public["n"]
    for message in (0, 1, 42, 255):
        ciphertext = encrypt(public, message, NONCE)
        assert 1 <= ciphertext < square
    assert encrypt(public, 7, NONCE) == encrypt(public, 7, NONCE)
    assert encrypt(public, 7, NONCE) != encrypt(public, 8, NONCE)
    fetched = answer(public, [42], build_query(public, 0, 1, NONCE))
    assert extract(keys, fetched)[1] == 42
    with pytest.raises(ValueError):
        encrypt(public, 256, NONCE)
    with pytest.raises(ValueError):
        encrypt(public, 1, b"short")


def test_public_query_fetches_every_row() -> None:
    keys = keygen(SEED)
    public = keys["public"]
    for index in range(len(DATABASE)):
        state = build_query(public, index, len(DATABASE), NONCE)
        assert state["phase"] == "queried"
        state = answer(public, DATABASE, state)
        assert state["phase"] == "answered"
        state, value = extract(keys, state)
        assert value == DATABASE[index]
        assert state["phase"] == "extracted"


def test_public_answer_verification() -> None:
    keys = keygen(SEED)
    public = keys["public"]
    state = answer(public, DATABASE, build_query(public, 2, len(DATABASE), NONCE))
    assert verify_answer(state) is True
    broken = dict(state)
    broken["answers"] = (0, state["answers"][1])
    assert verify_answer(broken) is False
    with pytest.raises(ValueError):
        build_query(public, 5, len(DATABASE), NONCE)
    with pytest.raises(ValueError):
        build_query(public, 0, 9, NONCE)
    with pytest.raises(ValueError):
        answer(public, DATABASE[:-1], build_query(public, 0, len(DATABASE), NONCE))


def test_public_phase_ordering() -> None:
    keys = keygen(SEED)
    public = keys["public"]
    with pytest.raises(ValueError):
        answer(public, DATABASE, {"phase": "opened"})
    state = build_query(public, 0, len(DATABASE), NONCE)
    with pytest.raises(ValueError):
        extract(keys, state)
    with pytest.raises(ValueError):
        verify_answer(state)
    answered = answer(public, DATABASE, state)
    with pytest.raises(ValueError):
        answer(public, DATABASE, answered)
    with pytest.raises(ValueError):
        extract({"public": public}, answered)