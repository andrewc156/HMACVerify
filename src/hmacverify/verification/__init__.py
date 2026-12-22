"""Keep published answers, byte checks and library agreement separate."""

from hmacverify.implementations import pycryptodome_backend, standard_library

BACKENDS = {"stdlib": standard_library.tag, "pycryptodome": pycryptodome_backend.tag}
PUBLIC_KEY = b"HMACVerify public test key v1"
