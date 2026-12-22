# Mathematical background

## HMAC as a function on bytes

Let $H$ be a hash with block size $B$ bytes and digest length $d$ bytes.
For SHA-256 the pair $(B,d)$ is $(64,32)$. For SHA-512 it is $(128,64)$.
Let $K'$ be $H(K)$ if the key is longer than one block, otherwise $K$.
Append zero bytes to $K'$ to obtain a block $K_0$ of exactly $B$ bytes.

[Section 2 of RFC 2104](https://www.rfc-editor.org/rfc/rfc2104#section-2)
defines the nested computation

$$
\operatorname{HMAC}_{K,H}(M) =
H\left((K_0 \oplus \mathrm{opad}) \parallel
 H\left((K_0 \oplus \mathrm{ipad}) \parallel M\right)\right).
$$

Here $\parallel$ concatenates bytes, $\oplus$ is bitwise XOR, and the pads
repeat `0x5c` and `0x36` respectively for one block. HMACVerify calls the
[Python standard library](https://docs.python.org/3/library/hmac.html) and
[PyCryptodome](https://www.pycryptodome.org/src/hash/hmac) to compute this function.
The two adapters accept immutable bytes and return a full binary digest.
Hexadecimal is a display and exchange format. The libraries receive the decoded bytes.

## What the comparisons mean

Let $T_i$ denote an answer published in [RFC 4231](https://www.rfc-editor.org/rfc/rfc4231#section-4)
and let $h_j$ denote one implementation for the chosen digest. The reference test is

$$
\operatorname{prefix}_{|T_i|}(h_j(K_i,M_i)) = T_i.
$$

Every backend must first produce a full-length tag. Case 5 publishes only
128 bits for both digests. No unpublished suffix enters the reference comparison.
The other six cases supply complete tags. Cases 6 and 7 exercise long keys,
and case 7 also has a long message.

For agreement we ask $h_1(K,M)=h_2(K,M)$ on full tags. Two implementations
can agree on an incorrectly encoded message. Conversely, a failure of agreement
does not identify which library is wrong without an independent answer.
These finite checks give evidence on the tested inputs. They provide no
universal correctness guarantee or security proof.

## From a matrix to a message

For numerical domain $D$ and fixed encoding parameters $\theta$, define

$$
S_{\theta}\colon M_{m\times n}(D)\longrightarrow\{0,1\}^{*}.
$$

Each output is a bit string of length divisible by eight. For dense raw encoding
let $E$ encode a single value into $b$ bytes in the selected byte order.
For zero-based indices, the first byte of $E(A_{ij})$ occurs at

$$
p_C(i,j)=b(in+j),\qquad p_F(i,j)=b(jm+i).
$$

Each formula visits the $mn$ elements exactly once, hence the raw length
is $mnb$. No stride, padding or unrelated parent buffer enters the message.
The two traversal orders agree for a single row or column. Transposition
exchanges them, so $S_C(A)=S_F(A^\mathsf{T})$ for dense raw input with
the same numerical type and byte order. The canonical headers generally differ.

A $1\times4$ row and a $2\times2$ matrix can have the same dense payload.
Interpreting `ff` as `uint8` gives 255 and as `int8` gives −1.
These are ambiguities of the raw representation, before authentication.
The [HVMX v1 specification](serialization_specification.md) fixes the type,
dimensions, representation and traversal. For fixed parameters, decoding
recovers the specified entries and element bit patterns. For sparse input
the set of stored coordinates is part of that definition.
