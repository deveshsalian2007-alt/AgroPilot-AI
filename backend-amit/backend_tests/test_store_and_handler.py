"""Tests for the DynamoDB store (fake table) and the Lambda handler (fake event)."""
import json
import unittest

from database.job_store import DynamoDBJobStore


class FakeTable:
    """Behaves like a DynamoDB table, but keeps items in a dict."""
    def __init__(self):
        self.items = {}

    def put_item(self, Item):
        # Real DynamoDB rejects Python floats; fail loudly if we ever send one.
        for k, v in Item.items():
            assert not isinstance(v, float), f"float in attribute {k}"
        self.items[Item["job_id"]] = Item

    def get_item(self, Key):
        item = self.items.get(Key["job_id"])
        return {"Item": item} if item else {}


class TestDynamoStore(unittest.TestCase):
    def test_roundtrip_with_floats_and_tamil(self):
        store = DynamoDBJobStore(table=FakeTable())
        job = {"job_id": "job-1", "status": "COMPLETED", "created_at": "2026-11-28T00:00:00Z",
               "evidence": {"ndvi": 0.62}, "text": "நெல்"}
        store.save(job)
        self.assertEqual(store.get("job-1"), job)
        self.assertIsNone(store.get("missing"))


class TestHandler(unittest.TestCase):
    def _event(self, method, path, body=None):
        return {
            "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "",
            "headers": {"host": "abc.lambda-url.ap-south-1.on.aws", "content-type": "application/json"},
            "requestContext": {"accountId": "anonymous", "domainName": "abc.lambda-url.ap-south-1.on.aws",
                               "http": {"method": method, "path": path, "protocol": "HTTP/1.1",
                                        "sourceIp": "1.2.3.4", "userAgent": "test"},
                               "stage": "$default", "time": "28/Nov/2026:00:00:00 +0000", "timeEpoch": 0},
            "body": body, "isBase64Encoded": False,
        }

    def test_health_through_lambda_handler(self):
        from handler import handler
        resp = handler(self._event("GET", "/api/health"), None)
        self.assertEqual(resp["statusCode"], 200)
        self.assertEqual(json.loads(resp["body"])["status"], "ok")


if __name__ == "__main__":
    unittest.main()
