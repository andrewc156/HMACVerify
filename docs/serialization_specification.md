# HVMX v1 serialization specification

HVMX is the project's binary format for a single two-dimensional matrix.
RFC 4231 does not define a matrix encoding. An HVMX message contains no HMAC,
key, compression, alignment padding or platform-native metadata.

## Interface

```python
import numpy as np
from hmacverify.serialization import deserialize, serialize
from hmacverify.serialization.validation import reference_bytes

a = np.array([[1, 2], [3, 4]], dtype="uint16")
raw = serialize(a, mode="raw", order="C", byteorder="big", dtype="uint16")
assert raw.hex() == "0001000200030004"
blob = serialize(a, order="F", byteorder="big")
assert blob == reference_bytes(a, order="F", byteorder="big")
np.testing.assert_array_equal(deserialize(blob), a)
```

`serialize` defaults to canonical mode, row-major traversal (`C`) and little-endian
payloads. `F` means column-major traversal. Storage follows the input object.
An optional `dtype` string asserts the numerical type. A mismatch raises `TypeError`.
Select a different type deliberately before calling the encoder. Arrays with masks,
object or complex elements, booleans, unlisted widths and non-matrices are rejected.

## Header

Canonical mode prepends exactly 32 bytes. The struct format is `>4sBBBBQQQ`.
All header integers are unsigned and big-endian, regardless of payload order.

| Byte offset | Width in bytes | Meaning |
|---:|---:|---|
| 0 | 4 | ASCII `HVMX`, hex `48 56 4d 58` |
| 4 | 1 | Version, exactly 1 |
| 5 | 1 | Type code from the table below |
| 6 | 1 | Storage, 1 dense, 2 CSR, 3 COO |
| 7 | 1 | Bit 0 selects big-endian when set. Bit 1 selects F when set. Bits 2–7 must be zero |
| 8 | 8 | Row count $m$ |
| 16 | 8 | Column count $n$ |
| 24 | 8 | Payload length in bytes, excluding this header |
| 32 | variable | Exactly the stated payload, with no trailing data |

| Code | Type | Width | Code | Type | Width |
|---:|---|---:|---:|---|---:|
| 1 | uint8 | 1 | 5 | int8 | 1 |
| 2 | uint16 | 2 | 6 | int16 | 2 |
| 3 | uint32 | 4 | 7 | int32 | 4 |
| 4 | uint64 | 8 | 8 | int64 | 8 |
| 9 | float32 | 4 | 10 | float64 | 8 |

Raw mode emits only the payload described below. It requires out-of-band
metadata for interpretation. `deserialize` expects one complete canonical message.

## Dense payload

Read values in logical row or column order, irrespective of memory layout.
Concatenate their fixed-width encodings. Empty dimensions give an empty payload.
The payload of a reversed view follows its logical indices, including negative strides.

For $A=\left(\begin{smallmatrix}1&2\\3&4\end{smallmatrix}\right)$ the following
are hand-checkable examples.

| Type | Order | Endian | Raw hexadecimal |
|---|---|---|---|
| uint8 | C | either | `01 02 03 04` |
| uint8 | F | either | `01 03 02 04` |
| uint16 | C | big | `00 01 00 02 00 03 00 04` |
| uint16 | C | little | `01 00 02 00 03 00 04 00` |

The entire canonical first example in little-endian mode is

```text
48 56 4d 58 01 01 01 00
00 00 00 00 00 00 00 02
00 00 00 00 00 00 00 02
00 00 00 00 00 00 00 04
01 02 03 04
```

Reshaping the same bytes as one row of four values changes the entries
at offsets 8 and 16. Viewing them as `int8` changes byte 5. A one-byte element
still records the requested endianness in the flags.

## Sparse payloads

Accept SciPy CSR and COO matrices and arrays. The output is a SciPy matrix
in the same storage family. The sparse axis limit is $2^{24}$ per dimension,
including on decode, to bound allocations for compressed pointer arrays.
All counts, coordinates and pointers below are unsigned 64-bit integers
in the **payload** byte order. Indices are zero-based.

Let $k$ count stored entries, including explicit zeros. Sort by $(i,j)$ for C
and by $(j,i)$ for F, with no repeated coordinate. Duplicate inputs are rejected
before summing. Some SciPy constructors already sum duplicates when converting
COO to CSR. Use a COO input to check duplicates before that conversion.

| Format | Consecutive fields | Length in bytes |
|---|---|---|
| COO | $k$, then $k$ row indices, $k$ column indices, $k$ values | $8+16k+bk$ |
| CSR | $k$, then $q+1$ pointers, $k$ minor indices, $k$ values | $8+8(q+1)+8k+bk$ |

For C, $q=m$, pointers describe rows and minor indices are columns.
For F, $q=n$, and the payload stores the CSR structure of the transpose.
Pointers then describe columns of the original and minor indices are rows.
The header always gives the original shape. The first pointer is zero,
the last is $k$, and the sequence never decreases. Equal adjacent pointers
represent an empty run. Minor indices within each run strictly increase.

For example, let a $2\times3$ matrix store 5 at $(0,2)$ and 7 at $(1,0)$.
The C-order CSR arrays are pointers `[0,1,2]`, minor indices `[2,0]` and
values `[5,7]`. F order yields `[0,1,1,2]`, `[1,0]` and `[7,5]`.
COO always stores row indices first, even in F order.

Dense, COO and CSR encodings differ even for identical mathematical entries.
An explicit zero has a coordinate and an encoded value. An absent entry has
neither. The codec never calls `eliminate_zeros`. Converting a dense input
to sparse before serialization may already have discarded signed zeros.

## Numerical equivalence and diagnostics

Signed integers use two's complement. The floating types use IEEE 754 binary32
and binary64. Endian conversion swaps whole element representations. This
preserves infinities, both signs of zero, NaN payloads and signaling bits present
in the input array. Arithmetic before encoding may have changed those bits.

The numerical assertion compares shapes, type names, storage families, stored
coordinates and values, considering NaNs equal. The separate byte assertion
also distinguishes zero signs and NaN bits. The independent oracle uses explicit
index loops and [Python struct](https://docs.python.org/3/library/struct.html).
For NaNs it packs the integer bit view to avoid a conversion through Python float.

Decoding returns native-endian values. Logical entries and widths survive,
while strides, source endianness, index widths, input sparse ordering and the
array-versus-matrix class of SciPy inputs need not. Re-encode with the same
options to reproduce identical bytes. A malformed header, invalid address,
duplicate coordinate or inconsistent length raises `ValueError`.

See [NumPy byte swapping](https://numpy.org/doc/stable/user/byteswapping.html),
[ndarray.tobytes](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tobytes.html),
[SciPy COO](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.coo_matrix.html)
and [SciPy CSR](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html).
