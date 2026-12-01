using PhysicsScene = KSP.Retooled.Physics.Tests.Scenes.PhysicsScene;
using NUnit.Framework;
using UnityEngine;

namespace KSP.Retooled.Physics.Tests.Conformance.Queries
{
    /// <summary>
    /// Statics moved all together, as KSP's floating origin moves them, far enough from the origin that each one's pose rounds
    /// a little differently.
    /// </summary>
    public class StaticShiftConformanceTests : PhysicsScene
    {
        private static readonly Vector3 Far = new Vector3(3000.0f, 0.0f, -2000.0f);
        // Clear of the scenery tiles.
        private static readonly Vector3 Home = Far + new Vector3(-60.0f, 0.0f, 0.0f);
        private static readonly Vector3 Shift = new Vector3(5.0f, 0.25f, -3.0f);

        private GameObject scenery;

        [SetUp]
        public void BuildScenery()
        {
            scenery = Track(new GameObject("scenery"));
            scenery.transform.position = Far;
            for (int x = 0; x < 10; x++)
            {
                for (int z = 0; z < 10; z++)
                {
                    GameObject tile = Box(Far + new Vector3(x * 5.0f, -0.5f, z * 5.0f), new Vector3(4.0f, 1.0f, 4.0f));
                    tile.transform.SetParent(scenery.transform, true);
                }
            }
        }

        [Test]
        public void ABodyStaysOnStaticsThatShiftEveryStep()
        {
            Rigidbody body = DynamicBox(Far + new Vector3(0.0f, 0.5f, 0.0f));
            Simulate(25);

            for (int i = 0; i < 300; i++)
            {
                scenery.transform.position += Shift;
                body.transform.position += Shift;
                Simulate(1);

                float height = body.position.y - scenery.transform.position.y;
                Assert.That(height, Is.EqualTo(0.5f).Within(0.02f), $"step {i}");
            }
        }

        [Test]
        public void ARayFindsAShiftedStaticWhereItWent()
        {
            GameObject marker = Box(Far + new Vector3(-20.0f, 0.0f, 0.0f), Vector3.one);
            marker.transform.SetParent(scenery.transform, true);
            Simulate(1);

            for (int i = 0; i < 300; i++)
            {
                Vector3 before = marker.transform.position;
                scenery.transform.position += Shift;
                Simulate(1);

                Vector3 after = marker.transform.position;
                Assert.That(UnityEngine.Physics.Raycast(after + Vector3.up * 5.0f, Vector3.down, out RaycastHit hit, 10.0f), Is.True, $"step {i}");
                Assert.That(hit.collider.gameObject, Is.SameAs(marker), $"step {i}");
                Assert.That(UnityEngine.Physics.Raycast(before + Vector3.up * 5.0f, Vector3.down, 10.0f), Is.False, $"left its place at step {i}");
            }
        }

        [Test]
        public void AStaticThatTurnsWhileTheRestShiftIsFoundWhereItTurned()
        {
            GameObject bar = Box(Far + new Vector3(-30.0f, 0.0f, 0.0f), new Vector3(10.0f, 1.0f, 1.0f));
            bar.transform.SetParent(scenery.transform, true);
            Simulate(1);

            scenery.transform.position += Shift;
            bar.transform.localRotation = Quaternion.Euler(0.0f, 90.0f, 0.0f);
            Simulate(1);

            Vector3 centre = bar.transform.position;
            Assert.That(UnityEngine.Physics.Raycast(centre + new Vector3(4.0f, 5.0f, 0.0f), Vector3.down, 10.0f), Is.False, "the old end");
            Assert.That(UnityEngine.Physics.Raycast(centre + new Vector3(0.0f, 5.0f, 4.0f), Vector3.down, out RaycastHit hit, 10.0f), Is.True, "the new end");
            Assert.That(hit.collider.gameObject, Is.SameAs(bar));
        }

        // KSP's scaled planets move their own way while the floating origin shifts everything else.
        [Test]
        public void AStaticThatMovesItsOwnWayIsFoundWhereItWent()
        {
            GameObject planet = Box(Far + new Vector3(-30.0f, 0.0f, 0.0f), Vector3.one);
            Simulate(1);

            for (int i = 0; i < 20; i++)
            {
                Vector3 before = planet.transform.position;
                scenery.transform.position += Shift;
                planet.transform.position += new Vector3(0.0f, 0.0f, 3.0f);
                Simulate(1);

                Vector3 after = planet.transform.position;
                Assert.That(UnityEngine.Physics.Raycast(after + Vector3.up * 5.0f, Vector3.down, out RaycastHit hit, 10.0f), Is.True, $"step {i}");
                Assert.That(hit.collider.gameObject, Is.SameAs(planet), $"step {i}");
                Assert.That(UnityEngine.Physics.Raycast(before + Vector3.up * 5.0f, Vector3.down, 10.0f), Is.False, $"left its place at step {i}");
            }
        }

        // A scene change destroys the static objects and creates new ones, possibly at the same positions. The new
        // colliders may also reuse the memory addresses of the old colliders.
        [Test]
        public void StaticsMadeAgainInTheSamePlaceHaveTheirNewLayer()
        {
            Simulate(1);
            Object.DestroyImmediate(scenery);
            BuildScenery();
            foreach (Transform tile in scenery.transform)
            {
                tile.gameObject.layer = 8;
            }

            Simulate(1);

            Vector3 above = Far + new Vector3(0.0f, 5.0f, 0.0f);
            Assert.That(UnityEngine.Physics.Raycast(above, Vector3.down, 10.0f, 1 << 8), Is.True);
            Assert.That(UnityEngine.Physics.Raycast(above, Vector3.down, 10.0f, ~(1 << 8)), Is.False);
        }

        // Scenery on a planet far from the active vessel is far from the origin until a floating origin shift brings it
        // close.
        [Test]
        public void AStaticMadeFarAwayIsFoundWhereAShiftBringsIt([Values(1e9f, 1e11f)] float distance)
        {
            GameObject block = Box(new Vector3(distance, 0.3f * distance, -0.7f * distance), new Vector3(4.0f, 1.0f, 4.0f));
            Simulate(2);

            block.transform.position = Far;
            Simulate(2);

            Assert.That(UnityEngine.Physics.Raycast(Far + new Vector3(1.5f, 5.0f, 1.5f), Vector3.down, out RaycastHit hit, 10.0f), Is.True);
            Assert.That(hit.collider.gameObject, Is.SameAs(block));
            AssertVector(Far + new Vector3(1.5f, 0.5f, 1.5f), hit.point, 0.01f, "hit point");
        }

        [Test]
        public void AStaticEnabledFarAwayIsFoundWhereAShiftBringsIt([Values(1e9f, 1e11f)] float distance)
        {
            GameObject block = Box(Far, new Vector3(4.0f, 1.0f, 4.0f));
            Simulate(2);

            block.SetActive(false);
            Simulate(1);
            block.transform.position = new Vector3(distance, 0.3f * distance, -0.7f * distance);
            block.SetActive(true);
            Simulate(2);

            block.transform.position = Far;
            Simulate(2);

            Assert.That(UnityEngine.Physics.Raycast(Far + new Vector3(1.5f, 5.0f, 1.5f), Vector3.down, out RaycastHit hit, 10.0f), Is.True);
            Assert.That(hit.collider.gameObject, Is.SameAs(block));
        }

        // A building can have several colliders on one game object.
        [Test]
        public void AStaticWithTwoCollidersMadeFarAwayIsFoundWhereAShiftBringsIt([Values(1e9f, 1e11f)] float distance)
        {
            GameObject building = TwoBoxBuilding(new Vector3(distance, 0.3f * distance, -0.7f * distance));
            Simulate(2);

            building.transform.position = Home;
            Simulate(2);

            AssertBothBoxesFound(building);
        }

        [Test]
        public void AStaticWithTwoCollidersEnabledFarAwayIsFoundWhereAShiftBringsIt([Values(1e9f, 1e11f)] float distance)
        {
            GameObject building = TwoBoxBuilding(Home);
            Simulate(2);

            building.SetActive(false);
            Simulate(1);
            building.transform.position = new Vector3(distance, 0.3f * distance, -0.7f * distance);
            building.SetActive(true);
            Simulate(2);

            building.transform.position = Home;
            Simulate(2);

            AssertBothBoxesFound(building);
        }

        // After a static body with several shapes comes home, each shape still moves with its own transform.
        [Test]
        public void AStaticWithTwoCollidersKeepsShiftingAfterComingHome()
        {
            GameObject building = TwoBoxBuilding(new Vector3(1e10f, 3e9f, -7e9f));
            Simulate(2);

            building.transform.position = Home;
            Simulate(2);
            for (int i = 0; i < 20; i++)
            {
                building.transform.position += Shift;
                Simulate(1);
                AssertBothBoxesFound(building);
            }
        }

        // KSC buildings collide with their meshes.
        [Test]
        public void AStaticMeshMadeFarAwayIsFoundWhereAShiftBringsIt([Values(1e9f, 1e11f)] float distance)
        {
            GameObject building = Track(new GameObject("mesh building"));
            building.transform.position = new Vector3(distance, 0.3f * distance, -0.7f * distance);
            Mesh cube = Track(GameObject.CreatePrimitive(PrimitiveType.Cube)).GetComponent<MeshFilter>().sharedMesh;
            MeshCollider collider = building.AddComponent<MeshCollider>();
            collider.sharedMesh = cube;
            building.transform.localScale = new Vector3(4.0f, 1.0f, 4.0f);
            Simulate(2);

            building.transform.position = Home;
            Simulate(2);

            Assert.That(UnityEngine.Physics.Raycast(Home + new Vector3(1.5f, 5.0f, 1.5f), Vector3.down, out RaycastHit hit, 10.0f), Is.True);
            Assert.That(hit.collider.gameObject, Is.SameAs(building));
            AssertVector(Home + new Vector3(1.5f, 0.5f, 1.5f), hit.point, 0.01f, "hit point");
        }

        private GameObject TwoBoxBuilding(Vector3 position)
        {
            GameObject building = Track(new GameObject("building"));
            building.transform.position = position;
            BoxCollider left = building.AddComponent<BoxCollider>();
            left.center = new Vector3(-6.0f, 0.0f, 0.0f);
            left.size = new Vector3(4.0f, 1.0f, 4.0f);
            BoxCollider right = building.AddComponent<BoxCollider>();
            right.center = new Vector3(6.0f, 0.0f, 0.0f);
            right.size = new Vector3(4.0f, 1.0f, 4.0f);
            return building;
        }

        private static void AssertBothBoxesFound(GameObject building)
        {
            Vector3 centre = building.transform.position;
            foreach (float side in new[] { -6.0f, 6.0f })
            {
                Vector3 above = centre + new Vector3(side + 1.5f, 5.0f, 1.5f);
                Assert.That(UnityEngine.Physics.Raycast(above, Vector3.down, out RaycastHit hit, 10.0f), Is.True, $"box at {side}");
                Assert.That(hit.collider.gameObject, Is.SameAs(building), $"box at {side}");
                AssertVector(above + new Vector3(0.0f, -4.5f, 0.0f), hit.point, 0.01f, $"hit point on box at {side}");
            }

            bool gap = UnityEngine.Physics.Raycast(centre + new Vector3(0.0f, 5.0f, 0.0f), Vector3.down, out RaycastHit stray, 10.0f);
            Assert.That(gap, Is.False, gap ? $"the gap: hit {stray.collider} at {stray.point - centre:F3}, normal {stray.normal:F3}, distance {stray.distance}" : "the gap");
        }

        [Test]
        public void AStaticThatGrowsWhileTheRestShiftIsFoundToItsNewEdge()
        {
            GameObject block = Box(Far + new Vector3(-30.0f, 0.0f, 0.0f), Vector3.one);
            block.transform.SetParent(scenery.transform, true);
            Simulate(1);

            scenery.transform.position += Shift;
            block.GetComponent<BoxCollider>().size = new Vector3(8.0f, 1.0f, 1.0f);
            Simulate(1);

            Vector3 centre = block.transform.position;
            Assert.That(UnityEngine.Physics.Raycast(centre + new Vector3(3.5f, 5.0f, 0.0f), Vector3.down, out RaycastHit hit, 10.0f), Is.True);
            Assert.That(hit.collider.gameObject, Is.SameAs(block));
        }
    }
}
