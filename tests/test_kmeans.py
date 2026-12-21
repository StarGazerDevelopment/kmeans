import io
import json
import math
import os
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from kmeans import KMeans, KMeansError, inertia, kmeans_pp_init, silhouette_score
from kmeans.cli import main


def make_blobs(centers, spread, per_center, seed):
    rng = random.Random(seed)
    points = []
    labels = []
    for index, (center, count) in enumerate(zip(centers, per_center)):
        for _ in range(count):
            points.append([c + rng.uniform(-spread, spread) for c in center])
            labels.append(index)
    return points, labels


class TestInit(unittest.TestCase):
    def test_pp_deterministic_and_distinct(self):
        points = [[float(i), 0.0] for i in range(10)]
        a = kmeans_pp_init(points, 3, seed=5)
        b = kmeans_pp_init(points, 3, seed=5)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3)
        self.assertEqual(len({tuple(c) for c in a}), 3)
        c = kmeans_pp_init(points, 3, seed=6)
        self.assertNotEqual(a, c)
        self.assertTrue(all(len(cent) == 2 for cent in a))

    def test_pp_errors(self):
        with self.assertRaises(KMeansError):
            kmeans_pp_init([[1.0]], 2)
        with self.assertRaises(KMeansError):
            kmeans_pp_init([[1.0]], 0)

    def test_pp_duplicates_handled(self):
        points = [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]]
        centroids = kmeans_pp_init(points, 3, seed=1)
        self.assertEqual(len(centroids), 3)


class TestClustering(unittest.TestCase):
    def test_symmetric_two_clusters_exact(self):
        points = [[-1.0], [-2.0], [-3.0], [1.0], [2.0], [3.0]]
        model = KMeans(k=2, seed=0).fit(points)
        # cluster indices depend on init order; assert the partition instead
        self.assertEqual(len(set(model.labels[:3])), 1)
        self.assertEqual(len(set(model.labels[3:])), 1)
        self.assertNotEqual(model.labels[0], model.labels[3])
        self.assertEqual(sorted(c[0] for c in model.centroids), [-2.0, 2.0])
        self.assertAlmostEqual(model.inertia_, 4.0)
        self.assertEqual(model.chosen_k, 2)

    def test_two_d_blobs(self):
        centers = [(0.0, 0.0), (10.0, 0.0), (5.0, 9.0)]
        points, truth = make_blobs(centers, 0.4, [12, 12, 12], seed=3)
        model = KMeans(k=3, seed=1, n_init=3).fit(points)
        # every planted cluster should map to exactly one found label
        for truth_label in range(3):
            found = {model.labels[i] for i, t in enumerate(truth) if t == truth_label}
            self.assertEqual(len(found), 1, (truth_label, found))
        self.assertEqual(len(set(model.labels)), 3)
        self.assertEqual(len({model.labels[i] for i in [0, 12, 24]}), 3)
        self.assertGreater(silhouette_score(points, model.labels), 0.8)

    def test_one_d_separation(self):
        points = [[-10.0], [-9.5], [-9.0], [0.0], [0.5], [10.0], [10.5]]
        model = KMeans(k=2, seed=4).fit(points)
        self.assertEqual(model.labels[0], model.labels[1])
        self.assertEqual(model.labels[1], model.labels[2])
        self.assertEqual(model.labels[3], model.labels[4])
        self.assertNotEqual(model.labels[2], model.labels[5])
        self.assertEqual(model.labels[5], model.labels[6])

    def test_inertia_decreases_with_k(self):
        points, _ = make_blobs([(0.0, 0.0), (4.0, 4.0), (9.0, 0.0)], 1.5, [15, 15, 15], seed=9)
        values = []
        for k in (1, 2, 3):
            model = KMeans(k=k, seed=0, n_init=2).fit(points)
            values.append(model.inertia_)
            self.assertTrue(all(labels in range(k) for labels in model.labels))
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])
        # 1-cluster inertia is exactly the sum of squared distances to the global mean
        mean_x = sum(p[0] for p in points) / len(points)
        mean_y = sum(p[1] for p in points) / len(points)
        expected = sum((x - mean_x) ** 2 + (y - mean_y) ** 2 for x, y in points)
        self.assertAlmostEqual(values[0], expected, places=9)

    def test_single_cluster(self):
        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        model = KMeans(k=1, seed=0).fit(points)
        self.assertEqual(model.labels, [0, 0, 0])
        self.assertEqual(model.centroids, [[1 / 3, 1 / 3]])
        self.assertEqual(model.chosen_k, 1)
        with self.assertRaises(KMeansError):
            silhouette_score(points, model.labels)

    def test_predict(self):
        points = [[-5.0], [-6.0], [5.0], [6.0]]
        model = KMeans(k=2, seed=2).fit(points)
        self.assertEqual(len(model.predict([[-5.5], [5.5]])), 2)
        self.assertEqual(model.predict([[-5.5]])[0], model.labels[0])
        self.assertEqual(model.predict([[5.5]])[0], model.labels[2])
        with self.assertRaises(KMeansError):
            model.predict([[1.0, 2.0]])
        with self.assertRaises(KMeansError):
            KMeans(k=2).predict([[1.0]])

    def test_empty_cluster_reseed_terminates(self):
        # many identical points plus one outlier forces an empty-cluster condition
        points = [[0.0, 0.0]] * 8 + [[10.0, 10.0]]
        model = KMeans(k=2, seed=1, tol=1e-12, max_iter=50).fit(points)
        self.assertEqual(len(model.centroids), 2)
        self.assertEqual(len(set(model.labels)), 2)
        self.assertAlmostEqual(model.centroids[0][0] + model.centroids[1][0], 10.0)

    def test_auto_k(self):
        centers = [(0.0, 0.0), (8.0, 0.0), (4.0, 7.0)]
        points, truth = make_blobs(centers, 0.3, [10, 10, 10], seed=11)
        model = KMeans(k=0, min_k=2, max_k=6, seed=0, n_init=2).fit(points)
        self.assertEqual(model.chosen_k, 3)
        self.assertEqual(len(model.history), 5)
        k3 = [item for item in model.history if item["k"] == 3][0]
        self.assertAlmostEqual(k3["silhouette"], max(item["silhouette"] for item in model.history))
        self.assertEqual(model.centroids, [c for c in model.centroids])
        self.assertEqual(len(model.predict(points)), 30)

    def test_auto_k_two_clusters(self):
        points, _ = make_blobs([(0.0, 0.0), (20.0, 0.0)], 0.5, [12, 12], seed=5)
        model = KMeans(k=0, min_k=2, max_k=5, seed=1, n_init=2).fit(points)
        self.assertEqual(model.chosen_k, 2)

    def test_validation(self):
        with self.assertRaises(KMeansError):
            KMeans(k=2).fit([])
        with self.assertRaises(KMeansError):
            KMeans(k=2).fit([[1.0], [2.0, 3.0]])
        with self.assertRaises(KMeansError):
            KMeans(k=2).fit([[1.0], ["x"]])
        with self.assertRaises(KMeansError):
            KMeans(k=2).fit([[float("nan")]])
        with self.assertRaises(KMeansError):
            KMeans(k=5).fit([[1.0], [2.0]])
        with self.assertRaises(KMeansError):
            KMeans(k=0, min_k=3, max_k=2).fit([[1.0], [2.0], [3.0]])
        with self.assertRaises(KMeansError):
            KMeans(k=0, min_k=2, max_k=10).fit([[1.0], [2.0], [3.0]])
        with self.assertRaises(KMeansError):
            silhouette_score([[1.0], [2.0]], [0])
        with self.assertRaises(KMeansError):
            silhouette_score([[1.0], [2.0]], [0, -1])
        with self.assertRaises(KMeansError):
            silhouette_score([[1.0], [2.0]], [0])


class TestSilhouetteAndInertia(unittest.TestCase):
    def test_silhouette_separated(self):
        # two tight clusters far apart: every point has a ~ 1, b >> a -> s ~ 0.9
        points = [[0.0], [1.0], [10.0], [11.0]]
        labels = [0, 0, 1, 1]
        score = silhouette_score(points, labels)
        # point 0: a=1, b=mean(10,11)=10.5 -> s=9.5/10.5=19/21
        # point 1: a=1, b=mean(9,10)=9.5  -> s=8.5/9.5=17/19
        self.assertAlmostEqual(score, (19 / 21 + 17 / 19) / 2, places=12)

    def test_silhouette_overlap(self):
        points = [[0.0], [1.0], [2.0], [3.0]]
        labels = [0, 0, 1, 1]
        score = silhouette_score(points, labels)
        # point0: a=1, b=mean(2,3)=2.5 -> s=0.6; point1: a=1, b=mean(1,2)=1.5 -> 0.3333
        self.assertAlmostEqual(score, (0.6 + 1 / 3 + 1 / 3 + 0.6) / 4, places=9)

    def test_silhouette_singleton(self):
        points = [[0.0], [1.0], [5.0]]
        labels = [0, 0, 1]
        score = silhouette_score(points, labels)
        # singleton scores 0; point0: a=1, b=5 -> 0.8; point1: a=1, b=4 -> 0.75
        self.assertAlmostEqual(score, (0.8 + 0.75 + 0.0) / 3, places=9)

    def test_inertia_function(self):
        points = [[0.0], [2.0], [10.0]]
        self.assertEqual(inertia(points, [0, 0, 1], [[1.0], [10.0]]), 2.0)


class TestCli(unittest.TestCase):
    def test_features_and_csv(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--features", "0,0;0.1,0.2;5,5;5.2,5.1;10,0;10.1,0.1", "--k", "3", "--seed", "1", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["k"], 3)
        self.assertEqual(payload["n"], 6)
        self.assertEqual(len(payload["labels"]), 6)
        self.assertEqual(len(payload["centroids"]), 3)
        self.assertGreater(payload["silhouette"], 0.9)
        self.assertEqual(payload["history"], [])

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "points.csv")
            with open(path, "w", encoding="utf-8-sig") as fh:
                fh.write("x,y\n")
                for x, y in [(0, 0), (0.2, 0.1), (0.1, -0.1), (10, 10), (10.2, 10.1), (9.9, 10.2)]:
                    fh.write(f"{x},{y}\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--data", path, "--k", "2", "--seed", "0", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["n"], 6)
            self.assertEqual(len(set(payload["labels"])), 2)
            self.assertEqual(payload["labels"][0], payload["labels"][1])
            self.assertEqual(payload["labels"][3], payload["labels"][4])
            self.assertNotEqual(payload["labels"][0], payload["labels"][3])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--data", path, "--k", "2", "--seed", "0"])
            self.assertEqual(rc, 0)
            self.assertIn("n=6 k=2", buf.getvalue())
            self.assertIn("cluster 0:", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--data", path, "--k", "0", "--min-k", "2", "--max-k", "4", "--seed", "0", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["k"], 2)
            self.assertEqual(len(payload["history"]), 3)
            self.assertTrue(all("silhouette" in item for item in payload["history"]))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--data", path, "--k", "0", "--min-k", "2", "--max-k", "3", "--seed", "0"])
            self.assertEqual(rc, 0)
            self.assertIn("silhouette=", buf.getvalue())

    def test_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--data", os.path.join(tmp, "missing.csv"), "--k", "2"]), 2)
                self.assertEqual(main(["--features", "1,2;bad", "--k", "2"]), 2)
                self.assertEqual(main(["--features", "1,2;3,4", "--k", "9"]), 2)
                self.assertEqual(main(["--features", "", "--k", "2"]), 2)
                self.assertEqual(main(["--features", "1,2;3,4", "--k", "-1"]), 2)
            bad = os.path.join(tmp, "bad.csv")
            with open(bad, "w", encoding="utf-8") as fh:
                fh.write("1,2\nx,3\n")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--data", bad, "--k", "1"]), 2)


if __name__ == "__main__":
    unittest.main()
