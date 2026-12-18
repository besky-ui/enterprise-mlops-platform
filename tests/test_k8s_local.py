import base64
import json
import unittest

from src.k8s_local import NAMESPACE, image_tag, secret_manifest, namespace_manifest


class K8sLocalTests(unittest.TestCase):
    def test_content_addressed_image_tag(self):
        self.assertEqual(image_tag("sha256:" + "a" * 64), "enterprise-mlops-platform:k8s-aaaaaaaaaaaa")
        with self.assertRaises(ValueError):
            image_tag("latest")

    def test_secret_is_namespaced_and_not_plaintext(self):
        key = "throwaway-local-test-key"
        obj = secret_manifest(key)
        self.assertEqual(obj["metadata"]["namespace"], NAMESPACE)
        self.assertEqual(base64.b64decode(obj["data"]["MLOPS_API_KEY"]).decode(), key)
        self.assertNotIn(key, json.dumps(obj))
        with self.assertRaises(ValueError):
            secret_manifest("short")

    def test_namespace_is_dedicated(self):
        self.assertEqual(namespace_manifest()["metadata"]["name"], "enterprise-mlops")


if __name__ == "__main__":
    unittest.main()
