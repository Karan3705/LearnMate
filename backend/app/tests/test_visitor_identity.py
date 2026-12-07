import unittest

from storage.visitor_identity import (
    InvalidVisitorToken,
    create_visitor_token,
    refresh_visitor_token,
    verify_visitor_token,
)


class VisitorIdentityTests(unittest.TestCase):
    def setUp(self):
        self.secret = "local-test-secret-with-at-least-32-bytes"

    def test_tokens_are_random_and_have_distinct_scopes(self):
        first = verify_visitor_token(
            create_visitor_token(self.secret, now=1_000), self.secret, now=1_001
        )
        second = verify_visitor_token(
            create_visitor_token(self.secret, now=1_000), self.secret, now=1_001
        )

        self.assertNotEqual(first.token, second.token)
        self.assertNotEqual(first.scope, second.scope)

    def test_refresh_keeps_the_same_scope_and_extends_expiration(self):
        original = verify_visitor_token(
            create_visitor_token(self.secret, now=1_000), self.secret, now=1_001
        )
        refreshed = verify_visitor_token(
            refresh_visitor_token(original, self.secret, now=2_000),
            self.secret,
            now=2_001,
        )

        self.assertEqual(refreshed.scope, original.scope)
        self.assertGreater(refreshed.expires_at, original.expires_at)

    def test_tampered_and_expired_tokens_are_rejected(self):
        token = create_visitor_token(self.secret, now=1_000)

        with self.assertRaises(InvalidVisitorToken):
            verify_visitor_token(token + "x", self.secret, now=1_001)
        with self.assertRaises(InvalidVisitorToken):
            verify_visitor_token(token, self.secret, now=1_000 + 30 * 24 * 60 * 60)

    def test_short_signing_secrets_are_rejected(self):
        with self.assertRaises(ValueError):
            create_visitor_token("too-short", now=1_000)


if __name__ == "__main__":
    unittest.main()
