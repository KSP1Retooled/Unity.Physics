using System.Collections.Generic;
using PhysicsScene = KSP.Retooled.Physics.Tests.Scenes.PhysicsScene;
using NUnit.Framework;
using UnityEngine;

namespace KSP.Retooled.Physics.Tests.Conformance.Contacts
{
    /// <summary>
    /// Test spin about the normal of a contact. A body that touches at one point spins freely, so the game can turn a
    /// kerbal in place by setting its angular velocity on every step. A body that rests on a wider patch is stopped.
    /// </summary>
    public class ContactTwistTests : PhysicsScene
    {
        private const int Steps = 50;

        public enum Surface
        {
            Ground,
            Hull,
            JointedHull,
            Mesh,
            SlopedMesh,
        }

        [Test]
        public void ACapsuleTurnsAsFastAsItIsSet([Values] Surface surface, [Values(4.0f, 1.0f, 0.25f)] float radiansPerSecond)
        {
            Rigidbody body = StandingCapsule(surface);

            float yaw = YawWhileTurning(body, radiansPerSecond);

            Assert.That(yaw, Is.EqualTo(Commanded(radiansPerSecond)).Within(0.02f * Commanded(radiansPerSecond)));
        }

        [Test]
        public void ACapsuleTurnsAsFastWhileItWalks()
        {
            Rigidbody body = StandingCapsule(Surface.Ground);

            float yaw = YawWhileTurning(body, 4.0f, 0.8f);

            Assert.That(yaw, Is.EqualTo(Commanded(4.0f)).Within(0.02f * Commanded(4.0f)));
        }

        [Test]
        public void ACapsuleStaysWhereItTurns()
        {
            Rigidbody body = StandingCapsule(Surface.Ground);
            Vector3 stood = body.position;

            YawWhileTurning(body, 4.0f);

            AssertVector(stood, body.position, 0.005f, "position");
        }

        [Test]
        public void ACapsuleKeepsItsFrictionAgainstSliding(
            [Values(Surface.Ground, Surface.Hull, Surface.JointedHull, Surface.Mesh)] Surface surface)
        {
            Rigidbody body = StandingCapsule(surface);
            float start = body.position.x;

            body.linearVelocity = new Vector3(2.0f, 0.0f, 0.0f);
            Simulate(100);

            Assert.That(body.linearVelocity.magnitude, Is.LessThan(0.01f), "friction stops it");
            Assert.That(body.position.x - start, Is.EqualTo(0.8f).Within(0.02f), "distance in m");
        }

        [Test]
        public void ASphereKeepsItsSpin()
        {
            Ground();
            GameObject ball = Track(new GameObject("ball"));
            ball.transform.position = new Vector3(0.0f, 0.5f, 0.0f);
            ball.AddComponent<SphereCollider>();

            Assert.That(SpinAfterOneSecond(ball.AddComponent<Rigidbody>()), Is.EqualTo(4.0f).Within(0.05f));
        }

        [Test]
        public void AFlatBoxStopsSpinning()
        {
            Ground();

            Assert.That(SpinAfterOneSecond(DynamicBox(new Vector3(0.0f, 0.5f, 0.0f))), Is.EqualTo(0.0f).Within(0.01f));
        }

        [Test]
        public void ATiltedBoxThatOverlapsTheGroundResistsSpin()
        {
            Ground();
            Rigidbody body = DynamicBox(new Vector3(0.0f, 0.42f, 0.0f));
            body.transform.rotation = Quaternion.Euler(3.0f, 0.0f, 3.0f);
            body.angularDamping = 0.0f;
            body.angularVelocity = 4.0f * Vector3.up;

            Simulate();

            Assert.That(body.angularVelocity.y, Is.LessThan(3.9f), "spin in rad/s after one step");
        }

        /// <summary>The spin in rad/s that is left one second after the settled body is spun at 4 rad/s.</summary>
        private static float SpinAfterOneSecond(Rigidbody body)
        {
            body.angularDamping = 0.0f;
            Simulate(25);
            body.angularVelocity = 4.0f * Vector3.up;
            Simulate(50);
            return body.angularVelocity.y;
        }

        /// <summary>An upright capsule with the size and mass of a kerbal's, settled on the surface.</summary>
        private Rigidbody StandingCapsule(Surface surface)
        {
            float top = 0.0f;
            switch (surface)
            {
                case Surface.Ground:
                    Ground();
                    break;
                case Surface.Hull:
                    Ground();
                    HullBox(0.0f);
                    top = 1.0f;
                    break;
                case Surface.JointedHull:
                    // The backend solves the contacts of jointed bodies with a different solver.
                    Ground();
                    HullBox(0.0f).gameObject.AddComponent<FixedJoint>().connectedBody = HullBox(4.0f);
                    top = 1.0f;
                    break;
                case Surface.Mesh:
                    MeshGround(0.0f);
                    break;
                case Surface.SlopedMesh:
                    MeshGround(10.0f);
                    break;
            }

            GameObject capsule = Track(new GameObject("capsule"));
            capsule.transform.position = new Vector3(0.0f, top + 0.25f, 0.0f);
            CapsuleCollider collider = capsule.AddComponent<CapsuleCollider>();
            collider.radius = 0.12f;
            collider.height = 0.47f;
            Rigidbody body = capsule.AddComponent<Rigidbody>();
            body.mass = 0.09f;
            body.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
            Simulate(25);
            return body;
        }

        private Rigidbody HullBox(float x)
        {
            Rigidbody box = DynamicBox(new Vector3(x, 0.5f, 0.0f), 1000.0f);
            box.transform.localScale = new Vector3(4.0f, 1.0f, 4.0f);
            return box;
        }

        /// <summary>A grid of triangles with 0.5 m cells, tilted about the x axis.</summary>
        private void MeshGround(float slopeDegrees)
        {
            const int side = 21;
            var vertices = new Vector3[side * side];
            var triangles = new List<int>();
            for (int z = 0; z < side; z++)
            {
                for (int x = 0; x < side; x++)
                {
                    int i = z * side + x;
                    vertices[i] = new Vector3((x - 10) * 0.5f, 0.0f, (z - 10) * 0.5f);
                    if (x < side - 1 && z < side - 1)
                    {
                        triangles.AddRange(new[] { i, i + side, i + 1, i + 1, i + side, i + side + 1 });
                    }
                }
            }

            GameObject ground = Track(new GameObject("mesh"));
            ground.transform.rotation = Quaternion.Euler(slopeDegrees, 0.0f, 0.0f);
            ground.AddComponent<MeshCollider>().sharedMesh = new Mesh { vertices = vertices, triangles = triangles.ToArray() };
        }

        /// <summary>The angle in degrees that the body turns about the vertical while its spin is set on every step.</summary>
        private static float YawWhileTurning(Rigidbody body, float radiansPerSecond, float? walk = null)
        {
            float yaw = 0.0f;
            float last = body.rotation.eulerAngles.y;
            for (int i = 0; i < Steps; i++)
            {
                body.angularVelocity = radiansPerSecond * Vector3.up;
                if (walk.HasValue)
                {
                    body.linearVelocity = new Vector3(walk.Value, body.linearVelocity.y, 0.0f);
                }

                Simulate();
                float now = body.rotation.eulerAngles.y;
                yaw += Mathf.DeltaAngle(last, now);
                last = now;
            }

            return yaw;
        }

        private static float Commanded(float radiansPerSecond)
        {
            return radiansPerSecond * Steps * Step * Mathf.Rad2Deg;
        }
    }
}
