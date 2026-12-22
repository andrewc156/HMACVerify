# HMACVerify

HMACVerify is a project for checking an HMAC-SHA-256 implementation using Python and [RFC 4231 test vectors](https://www.rfc-editor.org/rfc/rfc4231#section-4).

Each test vector provides a key, a message, and an expected authentication tag. The goal is to compute the tag for each key and message and compare it byte for byte with the expected value.
